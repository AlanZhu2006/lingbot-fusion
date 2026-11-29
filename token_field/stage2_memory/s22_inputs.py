"""Lossless local Hilti cam1 transport and frozen event definitions for S2-2."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
import tarfile
import cv2
import numpy as np
import yaml
from . import probe

SESSIONS = {
    "Jun": ("2025-06-18", 1), "Jul": ("2025-07-07", 1),
    "Dec1": ("2025-12-02", 1), "Dec2": ("2025-12-02", 2),
}
EVENTS = {"E1": ("Jun","Jul"), "E2": ("Jul","Dec1"), "E3": ("Dec1","Dec2"),
          "E4": ("Jun","Dec2"), "E5": ("Jun","Jul","Dec1","Dec2")}
ARMS = ("D","R","O","R-merge72","R-merge18")
READING = "Explicit place memory replicates if R-merge72 has lower RMSE than D in at least 4 of the 5 scored pair events E1-E4 plus the final session of E5 (6 scored events in total, require >=5/6), with the median relative RMSE reduction >=5%. Otherwise the June->July gain is not replicated."


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""): h.update(block)
    return h.hexdigest()


def extract(name, dst):
    from rosbags.typesys import Stores,get_typestore
    store=get_typestore(Stores.ROS2_JAZZY)
    date,run=SESSIONS[name]
    directory=probe.HILTI/f"data/floor_6/{date}/run_{run}/rosbag"
    bag=directory/"rosbag.db3"
    assert bag.stat().st_size=={"Dec1":4497391616,"Dec2":3333427200}[name]
    info=yaml.safe_load((directory/"metadata.yaml").read_text())["rosbag2_bagfile_information"]
    count=next(r["message_count"] for r in info["topics_with_message_count"] if r["topic_metadata"]["name"]=="/cam1/image_raw/compressed")
    calib,rect=probe.calibration()
    fx,fy,cx,cy=calib["cam1"]["intrinsics"]
    maps=cv2.fisheye.initUndistortRectifyMap(np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]),
        np.array(calib["cam1"]["distortion_coeffs"]),rect,probe.K_RECT,(504,280),cv2.CV_32FC1)
    h=hashlib.sha256(); stamps=[]; indices=[]
    tarpath=dst/f"{name}_rgb.tar"
    db=sqlite3.connect(bag.as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        (tid,)=db.execute("SELECT id FROM topics WHERE name='/cam1/image_raw/compressed'").fetchone()
        ids=db.execute("SELECT id FROM messages WHERE topic_id=? ORDER BY timestamp,id",(tid,)).fetchall()
        assert len(ids)==count
        with tarfile.open(tarpath.with_suffix(".tmp"),"w") as tar:
            for i in probe.sample_indices(count):
                (blob,)=db.execute("SELECT data FROM messages WHERE id=?",ids[i]).fetchone()
                msg=store.deserialize_cdr(blob,"sensor_msgs/msg/CompressedImage")
                bgr=cv2.imdecode(msg.data,cv2.IMREAD_COLOR)
                assert bgr.shape[:2]==(1440,1472)
                rgb=cv2.cvtColor(cv2.remap(bgr,*maps,cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                rgb=probe.cover_resize_with_K(rgb,probe.K_RECT,(512,288))[0]
                h.update(rgb.tobytes())
                ok,buf=cv2.imencode(".png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,5])
                assert ok
                member=tarfile.TarInfo(f"{len(stamps):04d}.png"); member.size=buf.nbytes
                tar.addfile(member,io.BytesIO(buf.tobytes()))
                stamp=msg.header.stamp
                stamps.append(stamp.sec*10**9+stamp.nanosec); indices.append(i)
    finally:
        db.close()
    assert np.all(np.diff(stamps)>0)
    tarpath.with_suffix(".tmp").replace(tarpath)
    return {"session":name,"date":date,"run":run,"frames":len(stamps),"cam1_count":count,"stamps_ns":stamps,
            "sensor_indices":indices,"rgb_sha256":h.hexdigest(),"tar_sha256":digest(tarpath),
            "bag_bytes":bag.stat().st_size,"bag_sha256":digest(bag)}


def prepare(dst, previous):
    cv2.setNumThreads(1)
    manifests={}
    with np.load(previous/"fixtures/hilti_input.npz") as fi:
        with tarfile.open(previous/"hilti_rgb.tar") as tar:
            total_hash=hashlib.sha256()
            for name,(date,run) in list(SESSIONS.items())[:2]:
                sel=np.flatnonzero(fi["sessions"]==date); h=hashlib.sha256()
                for i in sel:
                    rgb=decode(tar,f"{i:04d}.png")
                    h.update(rgb.tobytes()); total_hash.update(rgb.tobytes())
                manifests[name]=dict(session=name,date=date,run=run,frames=len(sel),rgb_sha256=h.hexdigest(),
                    sensor_indices=fi["sensor_indices"][sel].tolist(),stamps_ns=fi["stamps_ns"][sel].tolist())
            assert total_hash.hexdigest()==json.loads((previous/"fixtures/input_fixture.json").read_text())["hilti_prepared_rgb_sha256"]
    for s in ("Dec1","Dec2"):
        manifests[s]=extract(s,dst)
        date,run=SESSIONS[s]
        path=Path(f"groundtruth_all/floor_6_{date}_run_{run}.txt")
        shutil.copyfile(probe.HILTI/path,dst/"evaluator"/path)
    (dst/"fixtures/s22_inputs.json").write_text(json.dumps(manifests,indent=2)+"\n")
    for s,m in manifests.items():
        print(s,m["frames"],m["rgb_sha256"],flush=True)


def decode(tar,member):
    raw=np.frombuffer(tar.extractfile(member).read(),dtype=np.uint8)
    return cv2.cvtColor(cv2.imdecode(raw,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)


def images(bundle,sessions,meta):
    total=sum(meta[s]["frames"] for s in sessions)
    rgb=np.empty((total,288,512,3),dtype=np.uint8)
    offset=0
    for s in sessions:
        n=meta[s]["frames"]
        old=s in ("Jun","Jul")
        path=bundle/("hilti_rgb.tar" if old else f"{s}_rgb.tar")
        start=meta["Jun"]["frames"] if s=="Jul" else 0
        with tarfile.open(path) as tar:
            for j in range(n):
                rgb[offset+j]=decode(tar,f"{start+j:04d}.png")
        assert hashlib.sha256(rgb[offset:offset+n]).hexdigest()==meta[s]["rgb_sha256"]
        offset+=n
    return rgb


if __name__=="__main__":
    import sys
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
