"""Time traces from archived solves, without running inference."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


def main():
    dest=Path(__file__).resolve().parents[2]/"runs/stage1-diag2-20261128/round2"
    with TemporaryDirectory(dir=dest) as cache:
        os.environ["MPLCONFIGDIR"]=cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import ScalarFormatter
        def read(name):
            with (dest/name).open() as f:
                return list(csv.DictReader(f))
        def col(rows,k):
            return np.array([float(r[k]) for r in rows])
        d=read("D5_dt0_windows.csv")
        h=read("D6_hilti_frames.csv")
        fig,ax=plt.subplots(figsize=(8.1,2.8),layout="constrained")
        xs=col(d,"time_s")
        ys=col(d,"s_kin")
        ax.plot(xs,ys,c="#1c5d8a",lw=1.45)
        ax.set(xlabel="Seconds from first knot",ylabel="Kinetic variance ratio",yscale="log",
               xlim=(0,xs[-1]),title="OQ01 A1, 64 rings, zero IMU offset")
        ax.grid(axis="y",alpha=.22)
        ax.annotate(f"Final {ys[-1]:,.0f}",(xs[-1],ys[-1]),xytext=(-8,-15),textcoords="offset points",ha="right")
        fig.savefig(dest/"D5_dt0_scale.png",dpi=160)
        plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(8.1,4.6),sharex=True,layout="constrained")
        t=col(h,"exposure_s")
        ax=axes[0]
        for k,label,c in (("s_kin","Kinematics","#1c5d8a"),("s_bias","Bias walk","#b77a23"),("s_vis","Vision","#985175")):
            ax.plot(t,col(h,k),label=label,c=c,lw=1.5)
        ax.axhline(1,color=".5",linestyle="--",label="v2 (fixed)",lw=.8)
        ax.set(yscale="log",ylabel="Variance ratio",title="Hilti F6 run 1, A8, no LiDAR")
        ax.legend(loc="center right",ncol=2,fontsize=8)
        ax=axes[1]
        for n,c in (("v2","#686e74"),("D2","#1c5d8a")):
            ax.plot(t,col(h,n+"_first_pose_error_m"),c=c,lw=1.45,label=n)
        ax.set(xlabel="Exposure time from first camera (s)",ylabel="Map position error (m)\nFirst-pose alignment",xlim=(0,t[-1]))
        ax.legend(loc="upper left",ncol=2,fontsize=8)
        for ax in axes: ax.grid(axis="y",alpha=.22)
        fig.savefig(dest/"D6_hilti_scales_errors.png",dpi=160)
        plt.close(fig)


if __name__=="__main__":
    main()
