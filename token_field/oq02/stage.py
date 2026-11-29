"""Stage raw observations in the OQ01 binary format, without trajectory access."""
import io
import json
import os
import re
import shutil
import struct
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

ROOT = Path(__file__).resolve().parents[2]
DATA = Path('/home/asus/datasets/oxford_spires')
SEQ = DATA / 'observatory_quarter_02'
STAGE = ROOT / 'runs/long-oxford-oq02'
OUT = ROOT / 'runs/oq02-heldout-20261129'
INPUT = STAGE / 'input'
K = np.array([[252., 0, 251.5], [0, 252., 139.5], [0, 0, 1.]])
SIZE = (504, 280)


def budget(path, amount, log=True):
    if log:
        subprocess.run(['df', '-B1', str(path)], check=True)
    free = shutil.disk_usage(path).free
    if free - amount < 5 * 1024**3:
        raise OSError(f'Disk floor: {free} bytes available, next write budget {amount}')


def stage_spins():
    bag = next((SEQ / 'raw/rosbag').glob('*.bag'))
    budget(INPUT, 5_000_000_000)
    for src in (DATA / 'calib/cam-lidar-imu.yaml', SEQ / 'raw/imu.csv'):
        (STAGE / 'raw' / src.name).symlink_to(src)
    imu = np.loadtxt(STAGE / 'raw/imu.csv', skiprows=1, delimiter=',')
    times = imu[:, 0] + imu[:, 1] * 1e-9
    assert np.all(np.diff(times) > 0)
    np.savetxt(INPUT / 'imu.txt', np.column_stack([times, imu[:, 2:]]), fmt='%.9f')
    original = ROOT / 'runs/long-oxford'
    assert (STAGE / 'raw/cam-lidar-imu.yaml').read_bytes() == (original / 'raw/cam-lidar-imu.yaml').read_bytes()
    shutil.copyfile(original / 'input/fast.yaml', INPUT / 'fast.yaml')
    types = get_typestore(Stores.ROS1_NOETIC)
    fields = ['x','y','z','intensity','timestamp','ring']
    dtype = np.dtype(dict(names=fields, offsets=[0,4,8,16,24,32], formats=['<f4']*4+['<f8','<u2'], itemsize=48))
    records = []
    invalid = skipped = 0
    tmp = INPUT / 'spins.partial'
    with Reader(bag) as reader, tmp.open('xb') as stream:
        conn, = [c for c in reader.connections if c.topic == '/hesai/pandar']
        for _, _, buf in reader.messages(connections=[conn]):
            msg = types.deserialize_ros1(buf, conn.msgtype)
            assert not msg.is_bigendian and msg.height == 1 and msg.row_step == msg.width * msg.point_step
            assert msg.point_step == 48 and [(f.name,f.offset,f.datatype,f.count) for f in msg.fields] == list(zip(fields,[0,4,8,16,24,32],[7,7,7,7,8,4],[1]*6))
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            p = np.frombuffer(msg.data, dtype=dtype)
            x = np.column_stack([p[k] for k in fields])
            timed = np.abs(x[:,4] - stamp) < .25
            invalid += int(sum(~timed))
            x = x[timed & np.isfinite(x).all(1) & (np.linalg.norm(x[:,:3],axis=1) > .01)]
            x = x[np.argsort(x[:,4],kind='stable')]
            start, end = x[0,4], x[-1,4]
            assert abs(stamp - start) < .25 and end-start < .25
            if start < times[0] or end+.006 > times[-1]:
                skipped += 1
                continue
            assert not records or records[-1][0] < start
            x[:,4] -= start
            budget(INPUT, 12+24*len(x), False)
            stream.write(struct.pack('<dI',start,len(x)))
            stream.write(x.astype('<f4').tobytes())
            records.append([start,end,len(x),int(x[:,5].max())])
        stream.flush()
        os.fsync(stream.fileno())
    tmp.rename(INPUT/'spins.bin')
    np.savetxt(INPUT/'scan_index.txt',records,fmt=['%.9f','%.9f','%d','%d'])
    assert max(r[3] for r in records) == 63
    return dict(bag=str(bag), bag_spins=conn.msgcount, spins=len(records), without_full_imu=skipped, invalid_clock_returns=invalid, imu_samples=len(imu), spin_bytes=(INPUT/'spins.bin').stat().st_size)


def packet():
    cv2.setNumThreads(1)
    spec = yaml.safe_load((DATA/'calib/cam0.yaml').read_text())
    maps = cv2.fisheye.initUndistortRectifyMap(np.array(spec['camera_matrix']['data']).reshape(3,3), np.array(spec['distortion_coefficients']['data']), np.eye(3), K, SIZE, cv2.CV_32FC1)
    # Only read published image filenames, never pose or point data.
    rx = re.compile(r'"file_path"\s*:\s*"[^"]*_cam([012])_[^"/]*/([\d.]+\.jpg)"')
    paths = [[],[],[]]
    with (SEQ/'processed/colmap/transforms_colmap.json').open() as f:
        for line in f:
            for cam, name in rx.findall(line):
                paths[int(cam)].append(name)
    counts = list(map(len,paths))
    scans = np.loadtxt(INPUT/'scan_index.txt')
    # OQ01 FAST-LIO begins publishing at scan 3 after startup.
    lo,hi = scans[3,1], scans[-1,1]
    paths = [sorted(n for n in group if lo <= float(Path(n).stem) <= hi) for group in paths]
    ts = [np.array([float(Path(n).stem) for n in group]) for group in paths]
    nearest = [np.abs(t[:,None]-ts[0]).argmin(0) for t in ts]
    good = np.logical_and.reduce([abs(t[idx]-ts[0]) < .026 for t,idx in zip(ts,nearest)])
    selected = [n for n,ok in zip(paths[0],good) if ok]
    target = OUT/'bundle/oq02_cam0.tar'
    budget(target.parent, len(selected)*512_000)
    manifest = dict(K=K.tolist(),size=SIZE,cam0=[],frames={},published_camera_counts=counts)
    def add(tf, name, blob):
        info=tarfile.TarInfo(name)
        info.size=len(blob)
        tf.addfile(info,io.BytesIO(blob))
    with ZipFile(SEQ/'raw/images.zip') as z, tarfile.open(target.with_suffix('.tmp'),'x') as tf:
        for i, name in enumerate(selected):
            img=cv2.imdecode(np.frombuffer(z.read('cam0/'+name),np.uint8), cv2.IMREAD_COLOR)
            assert img.shape[:2] == (1080,1440)
            ok,jpg=cv2.imencode('.jpg',cv2.remap(img,*maps,cv2.INTER_LINEAR),[cv2.IMWRITE_JPEG_QUALITY,95])
            assert ok
            key=f'cam0_{i:04d}'
            add(tf,'rgb/'+key+'.jpg',jpg.tobytes())
            t=float(Path(name).stem)
            s=int(np.searchsorted(scans[:,1],t,side='right')-1)
            manifest['cam0'].append(key)
            manifest['frames'][key]=dict(timestamp=t,native=name,scan=s,scan_end=scans[s,1])
        add(tf,'manifest.json',json.dumps(manifest).encode())
    target.with_suffix('.tmp').rename(target)
    return dict(published_camera_counts=counts,cam0_frames=len(selected),first=selected[0],last=selected[-1],packet_bytes=target.stat().st_size)


if __name__ == '__main__':
    results = stage_spins()
    results.update(packet())
    (OUT/'staging.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)
