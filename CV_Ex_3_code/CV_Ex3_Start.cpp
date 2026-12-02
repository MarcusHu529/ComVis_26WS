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
#include <chrono>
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
            float weighted_intensity_sum = 0.0f; // Initialize the weighted intensity sum for the current pixel
            float total_weight = 0.0f; // Initialize the total weight for the current pixel
            neighbors.clear();
            cv::Point2i current_pixel(col,row); // Create a Point2i for the current pixel
            N(current_pixel, input_img, neighbors, ds, neighborhood_distance_global); // Get the neighbors of the current pixel within distance threshold
            for (size_t i = 0; i < neighbors.size(); i++) {
                cv::Point2i neighbor_pixel = neighbors[i]; // Get the neighbor pixel
                float spatial_weight = ws(ds(current_pixel, neighbor_pixel)); // Calculate the spatial weight based on the distance metric
                float color_weight = wc(dc(input_img->at<Color_Datatype>(row, col), input_img->at<Color_Datatype>(neighbor_pixel.y, neighbor_pixel.x))); // Calculate the color weight based on the color difference metric
                float weight = spatial_weight * color_weight; // Combine the spatial and color weights to get the final weight for the neighbor pixel
                // Accumulate the weighted intensity sum and total weight for the current pixel
                weighted_intensity_sum +=weight * input_img->at<Color_Datatype>(neighbor_pixel.y, neighbor_pixel.x); 
                total_weight += weight;
            }
            // Assign the new pixel value to the output image, ensuring we don't divide by zero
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
    // 1. Calculate the image derivatives using the Sobel operator. The derivatives are stored in Ix and Iy.
    cv::Mat Ix, Iy; 
    cv::Sobel(img, Ix, CV_16S, 1, 0, 3, 1, 0, cv::BORDER_DEFAULT);
    cv::Sobel(img, Iy, CV_16S, 0, 1, 3, 1, 0, cv::BORDER_DEFAULT);

    std::vector<cv::Point2i> neighbors;                              
    cv::Mat ev_img = cv::Mat::zeros(img.rows, img.cols, CV_32F);
    cv::Mat harris_corner_response_img = cv::Mat::zeros(img.rows, img.cols, CV_32F);
    // 2. Iterate over each pixel in the image to compute the Harris corner response
    for (int row = 0; row < img.rows; row++) {
        for (int col = 0; col < img.cols; col++) {
            // 3. Initialize the structure tensor for the current pixel
            cv::Mat s = cv::Mat::zeros(2, 2, CV_32F); 
            
            // 4. Find the neighborhood of the current pixel using the get_neighborhood function
            cv::Point2i current_pixel(col,row);
            neighbors.clear();
            N(current_pixel, &img, neighbors, ds, neighborhood_distance_global);

            // 5. Accumulate the contributions of each neighbor to the structure tensor 
            if (!neighbors.empty()) {
                float Kw = 1.0f / neighbors.size(); 
                
                // 6. Iterate over neighborhood pixels to compute the structure tensor
                for (size_t i = 0; i < neighbors.size(); i++) {
                    cv::Point2i neighbor_pixel = neighbors[i]; 
                    
                    // 7. Get the image derivatives at the neighbor pixel
                    short dx = Ix.at<short>(neighbor_pixel.y, neighbor_pixel.x);
                    short dy = Iy.at<short>(neighbor_pixel.y, neighbor_pixel.x);

                    // 8. Update the structure tensor with the contributions from the neighbor pixel
                    s.at<float>(0, 0) += Kw * dx *dx;
                    s.at<float>(0, 1) += Kw * dx *dy;
                    s.at<float>(1, 0) += Kw * dy *dx;
                    s.at<float>(1, 1) += Kw * dy *dy;
                }
            }
            // 9. Calculate the Harris corner response for the current pixel using the determinant and trace of the structure tensor
            // Calculate the eigenvalues of the structure tensor to determine the corner response
            float Sxx = s.at<float>(0, 0);
            float Sxy = s.at<float>(0, 1);
            float Syx = s.at<float>(1, 0);
            float Syy = s.at<float>(1, 1);
            ev_img.at<float>(row, col) = (Sxx + Syy - std::sqrt(std::pow(Sxx - Syy, 2) + 4 * Sxy * Syx)) / 2.0f;

            // Calculate the Harris corner response using the determinant and trace of the structure tensor
            float k = 0.06f; // Kappa variable for Harris corner detection
            float determinant = Sxx * Syy - Sxy * Syx;
            float trace = Sxx + Syy;
            harris_corner_response_img.at<float>(row, col) = determinant - k * std::pow(trace, 2);
        }
    }
    // 10. Normalize the Harris corner response image to the range [0, 1] for visualization
    cv::Mat ev_img_normalized, harris_corner_response_img_normalized;

    cv::normalize(ev_img, ev_img_normalized, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::imshow("Evs", ev_img_normalized);
    cv::normalize(harris_corner_response_img, harris_corner_response_img_normalized, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::imshow("Harris Corner Response", harris_corner_response_img_normalized);
    
    // 11. Non-maximum suppression and thresholding to identify corners
    cv::Mat ev_img_nms = ev_img_normalized.clone();
    for (int row = 0; row < img.rows; row++) {
        for (int col = 0; col < img.cols; col++) {
            cv::Point2i current_pixel(col, row);
            neighbors.clear();

            // Get the neighborhood of the current pixel for non-maximum suppression
            N(current_pixel, &ev_img_normalized, neighbors, ds, neighborhood_distance_global);
            uint8_t current_value = ev_img_normalized.at<uint8_t>(row, col);

            // Check if the current pixel is a local maximum in its neighborhood
            bool is_local_maximum = true;
            for (size_t i = 0; i < neighbors.size(); i++) {
                cv::Point2i neighbor = neighbors[i];

                // Ignore the current pixel
                if (neighbor == current_pixel) {
                    continue;
                }

                uint8_t neighbor_value = ev_img_normalized.at<uint8_t>(neighbor.y, neighbor.x);

                if (neighbor_value > current_value) {
                    is_local_maximum = false;
                    break;
                }
            }
            if (!is_local_maximum) {
                ev_img_nms.at<uint8_t>(row, col) = 0;
            }
        }
    }
    cv::imshow("EVs after NMS", ev_img_nms);

}

cv::Point get_max_response_from_matched_corner_filter(cv::Mat& img, int filter_size, cv::Range range_x, cv::Range range_y) {
    // 1. Create the matched filter
    cv::Mat corner_filter = cv::Mat::zeros(
        filter_size, filter_size, CV_16S);

    // 2. Initialize the entire filter with -1
    corner_filter = -1;

    // 3. Set the selected region to +1
    cv::Mat filter_ROI = corner_filter(range_x, range_y);
    filter_ROI = 1;

    // 4. Apply the filter to the image
    cv::Mat corner_res, res_normalized;

    cv::filter2D(img, corner_res, CV_32F, corner_filter);

    // 5. Normalize the response for visualization
    cv::normalize(corner_res, res_normalized, 0, 255, cv::NORM_MINMAX, CV_8U);

    // 6. Find the location with the maximum response
    cv::Point max_loc;

    cv::minMaxLoc(corner_res, 0, 0, 0, &max_loc);

    // 7. Display the response
    cv::imshow("Corner response", res_normalized);

    return max_loc;
}

void matched_filter_corner_detection(cv::Mat& img, cv::Mat& color_img) {
    int filter_size = 50;
    int filter_middle = 35;

    int offset_from_center = (filter_size >> 1) - filter_middle;

    // 1. Detect lower-right corner
    cv::Point lower_right_corner =
        get_max_response_from_matched_corner_filter(
            img, filter_size,
            cv::Range(0, filter_middle),
            cv::Range(0, filter_middle));

    lower_right_corner += cv::Point(
        -offset_from_center, -offset_from_center);

    cv::circle(color_img, lower_right_corner, 5,
               cv::Scalar(255, 0, 0), -1);

    wait_for_and_process_key_input();

    // 2. Detect lower-left corner
    cv::Point lower_left_corner =
        get_max_response_from_matched_corner_filter(
            img, filter_size,
            cv::Range(0, filter_middle),
            cv::Range(filter_size - filter_middle, filter_size));

    lower_left_corner += cv::Point(
        offset_from_center, -offset_from_center);

    cv::circle(color_img, lower_left_corner, 5,
               cv::Scalar(255, 0, 0), -1);

    wait_for_and_process_key_input();

    // 3. Detect upper-left corner
    cv::Point upper_left_corner =
        get_max_response_from_matched_corner_filter(
            img, filter_size,
            cv::Range(filter_size - filter_middle, filter_size),
            cv::Range(filter_size - filter_middle, filter_size));

    upper_left_corner += cv::Point(
        offset_from_center, offset_from_center);

    cv::circle(color_img, upper_left_corner, 5,
               cv::Scalar(255, 0, 0), -1);

    wait_for_and_process_key_input();

    // 4. Detect upper-right corner
    cv::Point upper_right_corner =
        get_max_response_from_matched_corner_filter(
            img, filter_size,
            cv::Range(filter_size - filter_middle, filter_size),
            cv::Range(0, filter_middle));

    upper_right_corner += cv::Point(
        -offset_from_center, offset_from_center);

    cv::circle(color_img, upper_right_corner, 5,
               cv::Scalar(255, 0, 0), -1);

    // 5. Connect the four detected corners
    cv::line(color_img, lower_left_corner, lower_right_corner,
             cv::Scalar(255, 255, 0));

    cv::line(color_img, lower_right_corner, upper_right_corner,
             cv::Scalar(255, 255, 0));

    cv::line(color_img, upper_right_corner, upper_left_corner,
             cv::Scalar(255, 255, 0));

    cv::line(color_img, upper_left_corner, lower_left_corner,
             cv::Scalar(255, 255, 0));

    cv::imshow("color", color_img);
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

    cv::Mat image2 = cv::imread("images/A4.png", cv::IMREAD_GRAYSCALE);
    cv::Mat color_image = cv::imread("images/A4.png", cv::IMREAD_COLOR);
    calculate_harris_corner_detection(image2,distance_difference_metric,get_neighborhood);
    matched_filter_corner_detection(image2, color_image);

    if (image.empty() || image2.empty() || color_image.empty()) {
        std::cerr << "Could not load image files." << std::endl;
        return -1;
    }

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
