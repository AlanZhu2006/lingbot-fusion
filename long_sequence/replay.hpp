// Offline transport for the upstream FAST-LIO2 node. Run after defining its callbacks.
#include <cstdlib>
#include <stdexcept>
class OxfordReplay {
    std::ifstream scans, imu;
    std::ofstream poses;
    std::string destination;
    double imu_t, a[3], g[3];
    bool pending;
    int scan = -1, emitted = 0;
    const int export_stride = std::getenv("LIO_EXPORT_STRIDE") ? std::stoi(std::getenv("LIO_EXPORT_STRIDE")) : 5;
    void read_imu() {
        pending = bool(imu >> imu_t >> a[0] >> a[1] >> a[2] >> g[0] >> g[1] >> g[2]);
    }
public:
    OxfordReplay(): scans(std::string(std::getenv("LIO_INPUT"))+"/spins.bin",std::ios::binary),
        imu(std::string(std::getenv("LIO_INPUT"))+"/imu.txt"),destination(std::getenv("LIO_OUT")) {
        poses.open(destination+"/poses.txt");
        if (!scans || !imu || !poses) throw std::runtime_error("missing replay inputs or destination");
        if (export_stride < 1) throw std::runtime_error("Invalid export stride");
        read_imu();
    }
    bool pump() {
        uint32_t n;
        double t;
        if (!scans.read(reinterpret_cast<char*>(&t),8)) return false;
        scans.read(reinterpret_cast<char*>(&n),4);
        if (n == 0 || n > 300000) throw std::runtime_error("invalid spin header");
        std::vector<float> raw(size_t(n)*6);
        if (!scans.read(reinterpret_cast<char*>(raw.data()),raw.size()*sizeof(float)))
            throw std::runtime_error("short spin");
        ++scan;
        pcl::PointCloud<velodyne_ros::Point> cloud;
        cloud.resize(n);
        for (size_t i=0;i<n;++i) {
            auto &p=cloud[i]; const float *v=&raw[6*i];
            p.x=v[0]; p.y=v[1]; p.z=v[2]; p.intensity=v[3]; p.time=v[4]; p.ring=uint16_t(v[5]);
        }
        sensor_msgs::PointCloud2::Ptr msg(new sensor_msgs::PointCloud2);
        pcl::toROSMsg(cloud,*msg); msg->header.stamp.fromSec(t); msg->header.frame_id="hesai";
        standard_pcl_cbk(msg);
        // Buffer the IMU sample that brackets the end of the spin, as the online synchronizer requires.
        const double horizon=t+cloud.points.back().time+0.006;
        while (pending && imu_t<=horizon) {
            sensor_msgs::Imu::Ptr m(new sensor_msgs::Imu);
            m->header.stamp.fromSec(imu_t);
            m->linear_acceleration.x=a[0]; m->linear_acceleration.y=a[1]; m->linear_acceleration.z=a[2];
            m->angular_velocity.x=g[0]; m->angular_velocity.y=g[1]; m->angular_velocity.z=g[2];
            imu_cbk(m); read_imu();
        }
        return true;
    }
    void record() {
        const Eigen::Matrix3d R=state_point.rot.toRotationMatrix()*state_point.offset_R_L_I.toRotationMatrix();
        const Eigen::Quaterniond q(R);
        const V3D t=state_point.pos+state_point.rot*state_point.offset_T_L_I;
        const auto P=kf.get_P();
        poses<<std::setprecision(17)<<lidar_end_time<<" "<<t.transpose()<<" "<<q.coeffs().transpose()<<" "<<effct_feat_num<<" "<<res_mean_last<<" "<<P.block<3,3>(0,0).trace()<<" "<<scan<<"\n";
        if (emitted++ % export_stride == 0) {
            char name[64]; std::snprintf(name,sizeof(name),"/deskew/%06d.bin",scan);
            std::ofstream f(destination+name,std::ios::binary);
            for (const auto &p:*feats_undistort) {
                float v[4]={p.x,p.y,p.z,p.intensity};
                f.write(reinterpret_cast<const char*>(v),sizeof(v));
            }
            if (!f) throw std::runtime_error("deskew output failed");
        }
    }
};
