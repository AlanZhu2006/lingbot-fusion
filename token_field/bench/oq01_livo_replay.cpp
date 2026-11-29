// Synchronous transport for FAST-LIVO2. The mapper receives only sensor messages.
#include "LIVMapper.h"
#include <pcl_conversions/pcl_conversions.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

int main(int argc, char **argv) try {
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh;
    image_transport::ImageTransport it(nh);
    LIVMapper mapper(nh);
    mapper.initializeSubscribersAndPublishers(nh, it);
    cv::setNumThreads(1);

    std::ifstream spins("/input/spins.bin", std::ios::binary);
    std::ifstream imu("/input/imu.txt"), images("/camera/images.txt");
    std::ofstream poses("/out/poses.txt");
    if (!spins || !imu || !images || !poses) throw std::runtime_error("missing stream");
    poses << std::setprecision(17);
    double imu_t, ax, ay, az, gx, gy, gz, image_t;
    std::string filename;
    auto read_imu = [&]() { return bool(imu >> imu_t >> ax >> ay >> az >> gx >> gy >> gz); };
    bool has_imu = read_imu();
    bool has_image = bool(images >> image_t >> filename);
    int emitted = 0, submitted = 0, scans = 0;
    double start;
    while (spins.read(reinterpret_cast<char*>(&start), sizeof(start))) {
        uint32_t n;
        if (!spins.read(reinterpret_cast<char*>(&n), sizeof(n)) || !n || n > 300000)
            throw std::runtime_error("invalid spin header");
        std::vector<float> raw(size_t(n) * 6);
        if (!spins.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float)))
            throw std::runtime_error("short spin");
        pcl::PointCloud<velodyne_ros::Point> cloud;
        cloud.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const float *v = &raw[6*i];
            auto &p = cloud[i];
            p.x = v[0]; p.y = v[1]; p.z = v[2]; p.intensity = v[3];
            // velodyne_handler divides the incoming field by 1000 to store milliseconds.
            p.time = v[4] * 1e6f;
            p.ring = static_cast<uint16_t>(v[5]);
        }
        sensor_msgs::PointCloud2::Ptr msg(new sensor_msgs::PointCloud2);
        pcl::toROSMsg(cloud, *msg);
        msg->header.stamp.fromSec(start);
        msg->header.frame_id = "hesai";
        mapper.standard_pcl_cbk(msg);
        ++scans;
        const double horizon = start + raw[6*(n-1)+4] + 0.006;
        while (has_imu && imu_t <= horizon) {
            sensor_msgs::Imu::Ptr m(new sensor_msgs::Imu);
            m->header.stamp.fromSec(imu_t);
            m->linear_acceleration.x = ax; m->linear_acceleration.y = ay; m->linear_acceleration.z = az;
            m->angular_velocity.x = gx; m->angular_velocity.y = gy; m->angular_velocity.z = gz;
            mapper.imu_cbk(m);
            has_imu = read_imu();
        }
        while (has_image && image_t <= horizon) {
            const cv::Mat bgr = cv::imread("/camera/" + filename, cv::IMREAD_COLOR);
            if (bgr.size() != cv::Size(504, 280)) throw std::runtime_error("invalid image " + filename);
            std_msgs::Header header;
            header.stamp.fromSec(image_t);
            header.frame_id = "cam0";
            mapper.img_cbk(cv_bridge::CvImage(header, "bgr8", bgr).toImageMsg());
            ++submitted;
            has_image = bool(images >> image_t >> filename);
        }
        auto &group = mapper.LidarMeasures;
        while (mapper.sync_packages(group)) {
            mapper.handleFirstFrame();
            mapper.processImu();
            mapper.stateEstimationAndMapping();
            if (group.lio_vio_flg != VIO) continue;
            const double t = group.measures.back().vio_time;
            if (mapper.p_imu->imu_need_init || group.last_lio_update_time != t)
                throw std::runtime_error("no initialized state at exposure");
            const auto &state = mapper._state;
            Eigen::Quaterniond q(state.rot_end * mapper.extR);
            Eigen::Vector3d xyz = state.pos_end + state.rot_end * mapper.extT;
            if (!q.coeffs().allFinite() || !xyz.allFinite() || std::abs(q.norm()-1) > 1e-6)
                throw std::runtime_error("invalid state at frame " + std::to_string(emitted));
            poses << t << " " << xyz.transpose() << " " << q.coeffs().transpose()
                  << " " << mapper.frame_num << std::endl;
            ++emitted;
        }
        if (!has_image && emitted == submitted) break;
    }
    std::cout << "OQ01 replay: spins=" << scans << " images=" << submitted << " poses=" << emitted
              << " mapped_lio_updates=" << mapper.frame_num << std::endl;
    if (has_image || submitted != 352 || emitted != submitted || !poses)
        throw std::runtime_error("incomplete camera exposure coverage");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "OQ01 replay failed: " << e.what() << std::endl;
    return 1;
}
