// TU Dresden, Inf, CV1 Ex2, Jannik Presberger
//-----------------------------------------------------------------------------
#include "opencv2/opencv.hpp"
#include <opencv2/highgui.hpp>
#include "opencv2/imgproc/imgproc.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/videoio/videoio.hpp"
#include "opencv2/highgui/highgui.hpp"
#include <iostream>
#include <functional>
#include <queue>
#include <vector>
#include <cmath>
#include <algorithm>

#define KEYCODE_ESC 27
#define KEYCODE_SPACE 32

enum Status_Code{
    STATUS_CONTINUE,
    STATUS_QUIT_APPLICATION
};


float distance_difference_metric(const cv::Point2i& v1, const cv::Point2i& v2);

template<typename Color_Datatype> float color_difference_metric(Color_Datatype c1, Color_Datatype c2);

float get_distance_metric_weight(float dist_metric);

float get_color_metric_weight(float color_metric);

void get_neighborhood(cv::Point2i v, cv::Mat* image, std::vector<cv::Point2i>& neighbors, float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), float distance_threshold);

template<typename Color_Datatype> void calculate_bilateral_filtering(   cv::Mat* input_img, cv::Mat* output_img,
                                                                        float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), 
                                                                        float (*dc)(Color_Datatype c1, Color_Datatype c2), 
                                                                        float (*ws)(float dist_metric), 
                                                                        float (*wc)(float color_metric), 
                                                                        void (*N)(cv::Point2i v, cv::Mat* image, std::vector<cv::Point2i>& neighbors, float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), float distance_threshold));

void calculate_harris_corner_detection( cv::Mat& img, 
                                        float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), 
                                        void (*N)(cv::Point2i v, cv::Mat* image, std::vector<cv::Point2i>& neighbors, float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), float distance_threshold));

Status_Code wait_for_and_process_key_input(){

    while(true){
        int keycode = cv::waitKey(0) & 0xEFFFFF;

        switch (keycode)
        {
        case KEYCODE_ESC:
            return STATUS_QUIT_APPLICATION;
        
        case KEYCODE_SPACE:
            return STATUS_CONTINUE;

        default:
            continue;
        }
    }

}

void help()
{
	std::cout << "\nTU Dresden, Inf, CV1 Ex3" << std::endl;
    std::cout << "Press Space to continue" << std::endl;
    std::cout << "Press Esc to quit the application" << std::endl;
}


// This code together with the block in the main function adds 3 trackbars/sliders to the main window which adjust 3 global variables (sigma_c_global,sigma_s_global and neighborhood_distance_global).
// You can use this to make certain parameters of your bilateral filter implementation variable, if you so choose.

typedef struct Trackbar_Input_Struct{
    cv::Mat* input_img;
    cv::Mat* output_img;
    double* adjustable_var;
}Trackbar_Input_Struct;

const int sigma_c_slider_max = 150;
int sigma_c_slider = 50;
double sigma_c_global = sigma_c_slider;

const int sigma_s_slider_max = 15;
int sigma_s_slider = 5;
double sigma_s_global = sigma_s_slider;

const int neighborhood_distance_slider_max = 15;
int neighborhood_distance_slider = 5;
double neighborhood_distance_global = neighborhood_distance_slider;

int microsec_trackbar_cooldown = 33000;
std::chrono::steady_clock::time_point last_trackbar_call_timestamp = std::chrono::steady_clock::now();

static void on_trackbar(int slider, void* user_data)
{
    std::chrono::steady_clock::time_point current_timestamp = std::chrono::steady_clock::now();

    if(std::chrono::duration_cast<std::chrono::microseconds>(current_timestamp - last_trackbar_call_timestamp).count() > microsec_trackbar_cooldown){
        last_trackbar_call_timestamp = current_timestamp;

        Trackbar_Input_Struct* input = (Trackbar_Input_Struct*)user_data;

        *(input->adjustable_var) = (double) slider;
        calculate_bilateral_filtering<uint8_t>(input->input_img,input->output_img,distance_difference_metric,color_difference_metric,get_distance_metric_weight,get_color_metric_weight,get_neighborhood);

        //std::cout << "sigma_c: " << sigma_c_global << std::endl;
        //std::cout << "sigma_s: " << sigma_s_global << std::endl;
        //std::cout << "neighborhood_distance: " << neighborhood_distance_global << std::endl;
        //std::cout << std::endl;

        cv::imshow( "Bilateral Fruits", *(input->output_img));
    }
}


float distance_difference_metric(const cv::Point2i& v1, const cv::Point2i& v2){

    float distance = std::sqrt(std::pow(v1.x - v2.x, 2) + std::pow(v1.y - v2.y, 2));

    return distance;
} 

template<typename Color_Datatype> float color_difference_metric(Color_Datatype c1, Color_Datatype c2){

    float color_distance = std::abs((float)c1 - (float)c2);

    return color_distance;
}

float get_distance_metric_weight(float dist_metric){

    // Use sigma_s_global as the standard deviation for the spatial Gaussian function
    float spatial_weight = std::exp(-std::pow(dist_metric, 2) / (2 * std::pow(sigma_s_global, 2))) * 1/(sigma_s_global * std::sqrt(2 * CV_PI));

    return spatial_weight;
}

float get_color_metric_weight(float color_metric){

    // Rational function for color difference weight calculation
    // float color_weight = 1 / (1 + std::pow(color_metric / sigma_c_global, 2));
    
    // Gaussian function for color difference weight calculation
    // Use sigma_c_global as the standard deviation for the color Gaussian function
    float color_weight = std::exp(-std::pow(color_metric, 2) / (2 * std::pow(sigma_c_global, 2))) * 1/(sigma_c_global * std::sqrt(2 * CV_PI));

    return color_weight;
}


void get_neighborhood(cv::Point2i v, cv::Mat* image, std::vector<cv::Point2i>& neighbors, float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), float distance_threshold){

    // using ceil to ensure that we include all pixels within the distance threshold, even if the threshold is not an integer
    int max_dist_int = (int)std::ceil(distance_threshold);

    // Calculate the bounding box for the neighborhood, ensuring we stay within image bounds
    int begin_row = std::max(v.y - max_dist_int, 0);
    int begin_col = std::max(v.x - max_dist_int, 0);
    int end_row = std::min(v.y + max_dist_int, image->rows);
    int end_col = std::min(v.x + max_dist_int, image->cols);

    // Clear the neighbors vector before populating it
    neighbors.clear();

    // Iterate over the bounding box and check each pixel's distance to the center pixel
    for (int row = begin_row; row < end_row; row++) {
        for (int col = begin_col; col < end_col; col++) {
            // Create a Point2i for the neighbor pixel
            cv::Point2i neighbor(col, row);
            // Add the neighbor to the list if it's within the distance threshold
            if (ds(v, neighbor) < distance_threshold) {
                neighbors.push_back(neighbor);
            }
        }
    }
    return;
}

template<typename Color_Datatype> void calculate_bilateral_filtering(   cv::Mat* input_img, cv::Mat* output_img,
                                                                        float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), 
                                                                        float (*dc)(Color_Datatype c1, Color_Datatype c2), 
                                                                        float (*ws)(float dist_metric), 
                                                                        float (*wc)(float color_metric), 
                                                                        void (*N)(cv::Point2i v, cv::Mat* image, std::vector<cv::Point2i>& neighbors, float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), float distance_threshold)){

    std::vector<cv::Point2i> neighbors;
    for(int row = 0 ; row < input_img->rows; row++){
        for(int col = 0 ; col < input_img->cols; col++){
            float weighted_intensity_sum = 0.0f;
            float total_weight = 0.0f;
            neighbors.clear();
            cv::Point2i current_pixel(col,row);
            N(current_pixel, input_img, neighbors, ds, neighborhood_distance_global);
            for (size_t i = 0; i < neighbors.size(); i++) {
                cv::Point2i neighbor_pixel = neighbors[i];
                float spatial_weight = ws(ds(current_pixel, neighbor_pixel));
                float color_weight = wc(dc(input_img->at<Color_Datatype>(row, col), input_img->at<Color_Datatype>(neighbor_pixel.y, neighbor_pixel.x)));
                float weight = spatial_weight * color_weight;
                weighted_intensity_sum +=weight * input_img->at<Color_Datatype>(neighbor_pixel.y, neighbor_pixel.x);
                total_weight += weight;
            }
            if (total_weight > 0.0f) {
                output_img->at<Color_Datatype>(row, col) = static_cast<Color_Datatype>(weighted_intensity_sum / total_weight);
            }
            else {
                output_img->at<Color_Datatype>(row, col) = input_img->at<Color_Datatype>(row, col);
            }
        }
    }

}


void calculate_harris_corner_detection( cv::Mat& img, 
                                        float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), 
                                        void (*N)(cv::Point2i v, cv::Mat* image, std::vector<cv::Point2i>& neighbors, float (*ds)(const cv::Point2i& v1, const cv::Point2i& v2), float distance_threshold)){


    //task 8

}



int main( int argc, char** argv )
{
	help();
    
	char* filename = (char*)"images/fruits_noisy.jpg";
    cv::Mat image = imread(filename, cv::IMREAD_GRAYSCALE);

    cv::Mat output_img = cv::Mat::zeros(image.rows,image.cols,CV_8U);


	cv::namedWindow( "Fruits!",cv::WINDOW_KEEPRATIO);
	cv::imshow( "Fruits!", image );

    cv::namedWindow( "Bilateral Fruits",cv::WINDOW_AUTOSIZE);

    calculate_bilateral_filtering<uint8_t>(&image,&output_img,distance_difference_metric,color_difference_metric,get_distance_metric_weight,get_color_metric_weight,get_neighborhood);

    cv::imshow( "Bilateral Fruits", output_img);


    char sigma_c_trackbar_name[50] = "sigma_c";
    Trackbar_Input_Struct trackbar_sigma_c_input{&image,&output_img,&sigma_c_global};

    cv::createTrackbar( sigma_c_trackbar_name, "Bilateral Fruits", nullptr, sigma_c_slider_max, on_trackbar,&trackbar_sigma_c_input);
    cv::setTrackbarPos(sigma_c_trackbar_name,"Bilateral Fruits",sigma_c_slider);
    cv::setTrackbarMin(sigma_c_trackbar_name,"Bilateral Fruits",1);


    char sigma_s_trackbar_name[50] = "sigma_s";
    Trackbar_Input_Struct trackbar_sigma_s_input{&image,&output_img,&sigma_s_global};

    cv::createTrackbar( sigma_s_trackbar_name, "Bilateral Fruits", nullptr, sigma_s_slider_max, on_trackbar,&trackbar_sigma_s_input);
    cv::setTrackbarPos(sigma_s_trackbar_name,"Bilateral Fruits",sigma_s_slider);
    cv::setTrackbarMin(sigma_s_trackbar_name,"Bilateral Fruits",1);

    char neighborhood_distance_trackbar_name[50] = "neighborhood_distance";
    Trackbar_Input_Struct trackbar_neighborhood_distance_input{&image,&output_img,&neighborhood_distance_global};

    cv::createTrackbar( neighborhood_distance_trackbar_name, "Bilateral Fruits", nullptr, neighborhood_distance_slider_max, on_trackbar,&trackbar_neighborhood_distance_input);
    cv::setTrackbarPos(neighborhood_distance_trackbar_name,"Bilateral Fruits",neighborhood_distance_slider);
    cv::setTrackbarMin(neighborhood_distance_trackbar_name,"Bilateral Fruits",1);
    on_trackbar( neighborhood_distance_slider, &trackbar_neighborhood_distance_input);


    if(wait_for_and_process_key_input() == STATUS_QUIT_APPLICATION) return 0;

    return 0;

}
