// Included after the upstream callbacks and before h_share_model. The transport,
// poses.txt formatting and scan selection are inherited verbatim from OxfordReplay.
#include "replay.hpp"
#include <cstdint>
#include <limits>

class InstrumentedReplay : public OxfordReplay {
    using Pose = Eigen::Matrix<double, 7, 1>;
    using Matrix6 = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;
    std::ofstream sidecar;
    Pose prior_imu, prior_lidar;
    Matrix6 prior, info;
    Eigen::Vector3d velocity_variances;
    Eigen::Vector4d linearization_xyzw;
    uint32_t iterations, features;
    double residual;

    static Pose imu_pose(const state_ikfom &s) {
        Pose pose;
        pose << s.pos, s.rot.coeffs();
        return pose;
    }
    static Pose lidar_pose(const state_ikfom &s) {
        Pose pose;
        const Eigen::Quaterniond q(s.rot.toRotationMatrix() * s.offset_R_L_I.toRotationMatrix());
        pose << s.pos + s.rot * s.offset_T_L_I, q.coeffs();
        return pose;
    }
    template<class T> void write(const T *values, size_t n = 1) {
        sidecar.write(reinterpret_cast<const char*>(values), sizeof(T) * n);
    }
public:
    InstrumentedReplay() : sidecar(std::string(std::getenv("LIO_OUT")) + "/lio_sidecar.bin",
                                   std::ios::binary) {
        const uint16_t one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) != 1 || sizeof(double) != 8)
            throw std::runtime_error("sidecar requires little-endian binary64");
        sidecar.exceptions(std::ios::badbit | std::ios::failbit);
    }
    template<class Cov> void record_prior(const state_ikfom &s, const Cov &P) {
        // Additive p_W, right R_WI Exp(dtheta_I), not a single SE(3) twist.
        // Marginal covariance block of the full 23-DOF propagated state.
        prior = P.template block<6,6>(0,0);
        velocity_variances = P.diagonal().template segment<3>(12);
        prior_imu = imu_pose(s);
        prior_lidar = lidar_pose(s);
        iterations = 0;
    }
    void begin_iteration(const state_ikfom &s) {
        ++iterations;  // includes an invalid callback, even if no Jacobian follows
        features = 0;
        residual = std::numeric_limits<double>::quiet_NaN();
        info.setZero();
        linearization_xyzw = s.rot.coeffs();
    }
    template<class Derived> void capture_jacobian(const Eigen::MatrixBase<Derived> &hx,
                                                  int count, double mean, double variance) {
        // h_i=[n_W, (R_IL p_L+t_IL) x (R_WI^T n_W), extrinsic columns].
        // Dense solve: (P_i/variance)^-1 + padded h_x^T h_x. Thus the
        // measurement contribution in information units is h_x^T h_x / variance.
        // P_i=J(dx) P^- J(dx)^T, dx=x_i boxminus x^-. SO(3) blocks use
        // J_r(v)=A(v)^T. At exit J_r is applied again with the accepted step,
        // giving P^+=J_step (I-Kh) P_i J_step^T (S2 has its own Nx Mx block).
        // H here precedes that last step. Store its actual linearization attitude.
        const auto h = hx.template leftCols<6>();
        info.noalias() = h.transpose() * h / variance;
        features = count;
        residual = mean;
    }
    void record() {
        OxfordReplay::record();
        const uint32_t id = scan_id();
        const Pose post_imu = imu_pose(state_point), post_lidar = lidar_pose(state_point);
        const Matrix6 post = kf.get_P().block<6,6>(0,0);
        write(&id);
        write(&lidar_end_time);
        write(prior_imu.data(), 7);
        write(prior_lidar.data(), 7);
        write(post_imu.data(), 7);
        write(post_lidar.data(), 7);
        write(prior.data(), 36);
        write(post.data(), 36);
        write(info.data(), 36);
        write(&features);
        write(&residual);
        write(&iterations);
        write(velocity_variances.data(), 3);
        write(linearization_xyzw.data(), 4);
    }
};

// Function-local construction preserves transport startup in main; h_share_model
// sees the same writer and never changes any KF or matching input.
static InstrumentedReplay &replay_writer() {
    static InstrumentedReplay writer;
    return writer;
}
