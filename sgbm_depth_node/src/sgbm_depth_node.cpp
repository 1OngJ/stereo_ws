#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.h>
#include <sensor_msgs/CameraInfo.h>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>

#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

using namespace sensor_msgs;
using namespace message_filters;

class StereoDepthNode {
private:
    ros::NodeHandle nh_;
    ros::NodeHandle nh_private_;

    image_transport::ImageTransport it_;
    image_transport::Publisher depth_pub_;
    image_transport::Publisher depth_visual_pub_;
    ros::Publisher info_pub_;

    typedef sync_policies::ApproximateTime<Image, Image, CameraInfo> SyncPolicy;
    boost::shared_ptr<Synchronizer<SyncPolicy>> sync_;
    boost::shared_ptr<Subscriber<Image>> left_sub_;
    boost::shared_ptr<Subscriber<Image>> right_sub_;
    boost::shared_ptr<Subscriber<CameraInfo>> info_sub_;

    cv::Ptr<cv::StereoSGBM> sgbm_;
    cv::Ptr<cv::StereoBM> bm_;

    sensor_msgs::CameraInfo current_cam_info_;
    bool has_cam_info_;
    double focal_length_fx_;
    double baseline_m_;

    std::string algorithm_type_; // "sgbm" or "bm"
    int param_num_disparities_;
    int param_block_size_;
    double param_min_depth_;
    double param_max_depth_;
    
    // === BM 特有参数 ===
    int param_pre_filter_size_;
    int param_pre_filter_cap_;
    int param_texture_threshold_;
    int param_uniqueness_ratio_;
    int param_speckle_window_size_;
    int param_speckle_range_;

    std::string topic_left_image_;
    std::string topic_right_image_;
    std::string topic_camera_info_;

public:
    StereoDepthNode() : nh_private_("~"), it_(nh_), has_cam_info_(false), focal_length_fx_(0.0) {
        // 1. 加载参数
        loadParameters();

        // 2. 初始化发布器
        depth_pub_ = it_.advertise("depth_image", 1);
        depth_visual_pub_ = it_.advertise("depth_image_visual", 1);
        info_pub_ = nh_.advertise<sensor_msgs::CameraInfo>("camera_info", 1);

        // 3. 初始化订阅器
        left_sub_.reset(new Subscriber<Image>(nh_, topic_left_image_, 1));
        right_sub_.reset(new Subscriber<Image>(nh_, topic_right_image_, 1));
        info_sub_.reset(new Subscriber<CameraInfo>(nh_, topic_camera_info_, 1));

        sync_.reset(new Synchronizer<SyncPolicy>(SyncPolicy(10), *left_sub_, *right_sub_, *info_sub_));
        sync_->registerCallback(boost::bind(&StereoDepthNode::stereoCallback, this, _1, _2, _3));

        // 4. 根据参数初始化对应的算法
        if (algorithm_type_ == "sgbm") {
            initSGBM();
        } else if (algorithm_type_ == "bm") {
            initBM();
        } else {
            ROS_ERROR("Unknown algorithm type: %s. Defaulting to SGBM.", algorithm_type_.c_str());
            algorithm_type_ = "sgbm";
            initSGBM();
        }

        ROS_INFO("Stereo Node Initialized using [%s] algorithm.", algorithm_type_.c_str());
        ROS_INFO("Params: NumDisparities=%d, BlockSize=%d", param_num_disparities_, param_block_size_);
    }

    void loadParameters() {
        // 核心切换开关
        nh_private_.param<std::string>("stereo_algorithm", algorithm_type_, "sgbm");

        // 通用参数
        nh_private_.param("num_disparities", param_num_disparities_, 32);
        nh_private_.param("block_size", param_block_size_, 5);
        nh_private_.param("baseline", baseline_m_, 0.050);
        nh_private_.param("min_depth_limit", param_min_depth_, 0.1);
        nh_private_.param("max_depth_limit", param_max_depth_, 10.0);

        // BM 特有参数
        nh_private_.param("bm_pre_filter_size", param_pre_filter_size_, 9);
        nh_private_.param("bm_pre_filter_cap", param_pre_filter_cap_, 31);
        nh_private_.param("bm_texture_threshold", param_texture_threshold_, 10);
        nh_private_.param("bm_uniqueness_ratio", param_uniqueness_ratio_, 15);
        nh_private_.param("bm_speckle_window_size", param_speckle_window_size_, 100);
        nh_private_.param("bm_speckle_range", param_speckle_range_, 32);

        // 话题配置
        nh_private_.param<std::string>("left_image_topic", topic_left_image_, "/camera/infra1/image_rect_raw");
        nh_private_.param<std::string>("right_image_topic", topic_right_image_, "/camera/infra2/image_rect_raw");
        nh_private_.param<std::string>("camera_info_topic", topic_camera_info_, "/camera/infra1/camera_info");
    }

    void validateNumDisparities() {
        if (param_num_disparities_ % 16 != 0) {
            int new_disp = ((param_num_disparities_ / 16) + 1) * 16;
            ROS_WARN("num_disparities (%d) must be divisible by 16. Auto-adjusting to %d", param_num_disparities_, new_disp);
            param_num_disparities_ = new_disp;
        }
    }

    void initSGBM() {
        validateNumDisparities();

        sgbm_ = cv::StereoSGBM::create(
            0,                      
            param_num_disparities_, 
            param_block_size_,      
            8 * param_block_size_ * param_block_size_,
            32 * param_block_size_ * param_block_size_,
            1, 63, 0, 0, 0,
            cv::StereoSGBM::MODE_SGBM
        );
    }

    void initBM() {
        validateNumDisparities();

        bm_ = cv::StereoBM::create(param_num_disparities_, param_block_size_);

        bm_->setPreFilterType(cv::StereoBM::PREFILTER_NORMALIZED_RESPONSE);
        bm_->setPreFilterSize(param_pre_filter_size_);       
        bm_->setPreFilterCap(param_pre_filter_cap_);       
        bm_->setMinDisparity(0);        
        bm_->setTextureThreshold(param_texture_threshold_); 
        bm_->setUniquenessRatio(param_uniqueness_ratio_);    
        bm_->setSpeckleWindowSize(param_speckle_window_size_); 
        bm_->setSpeckleRange(param_speckle_range_);
    }

    void stereoCallback(const ImageConstPtr& left_msg, const ImageConstPtr& right_msg, const CameraInfoConstPtr& info_msg) {
        if (focal_length_fx_ == 0.0) {
            current_cam_info_ = *info_msg;
            focal_length_fx_ = info_msg->P[0];
            ROS_INFO("Focal Length received: %.2f", focal_length_fx_);
        }

        cv_bridge::CvImagePtr cv_ptr_left, cv_ptr_right;
        try {
            cv_ptr_left = cv_bridge::toCvCopy(left_msg, sensor_msgs::image_encodings::MONO8);
            cv_ptr_right = cv_bridge::toCvCopy(right_msg, sensor_msgs::image_encodings::MONO8);
        } catch (cv_bridge::Exception& e) {
            ROS_ERROR("cv_bridge exception: %s", e.what());
            return;
        }

        cv::Mat disparity_map;
        
        if (algorithm_type_ == "sgbm") {
            sgbm_->compute(cv_ptr_left->image, cv_ptr_right->image, disparity_map);
        } else {
            bm_->compute(cv_ptr_left->image, cv_ptr_right->image, disparity_map);
        }

        cv::Mat depth_map = cv::Mat::zeros(disparity_map.rows, disparity_map.cols, CV_32FC1);

        for (int y = 0; y < disparity_map.rows; y++) {
            for (int x = 0; x < disparity_map.cols; x++) {
                short raw_disp = disparity_map.at<short>(y, x);
                if (raw_disp > 0) {
                    double disparity = (double)raw_disp / 16.0;
                    float depth_z = (float)((focal_length_fx_ * baseline_m_) / disparity);
                    
                    if (depth_z >= param_min_depth_ && depth_z <= param_max_depth_) {
                        depth_map.at<float>(y, x) = depth_z;
                    }
                }
            }
        }

        cv_bridge::CvImage cv_img;
        cv_img.header = left_msg->header;
        cv_img.encoding = sensor_msgs::image_encodings::TYPE_32FC1;
        cv_img.image = depth_map;
        depth_pub_.publish(cv_img.toImageMsg());

        current_cam_info_.header = left_msg->header;
        info_pub_.publish(current_cam_info_);

        publishVisual(depth_map, left_msg->header);
    }

    void publishVisual(const cv::Mat& depth_map, const std_msgs::Header& header) {
        cv::Mat visual_img, depth_display;
        depth_map.convertTo(depth_display, CV_8UC1, 255.0 / 4.0); 
        cv::applyColorMap(depth_display, visual_img, cv::COLORMAP_JET);
        
        cv::Mat mask;
        cv::compare(depth_display, 0, mask, cv::CMP_EQ);
        visual_img.setTo(cv::Scalar(0,0,0), mask);

        cv_bridge::CvImage cv_img_vis;
        cv_img_vis.header = header;
        cv_img_vis.encoding = sensor_msgs::image_encodings::BGR8;
        cv_img_vis.image = visual_img;
        depth_visual_pub_.publish(cv_img_vis.toImageMsg());
    }
};

int main(int argc, char **argv)
{
    ros::init(argc, argv, "stereo_depth_node");
    StereoDepthNode node;
    ros::spin();
    return 0;
}