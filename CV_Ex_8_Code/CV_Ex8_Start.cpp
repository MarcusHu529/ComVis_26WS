// TU Dresden, Inf, CV1 Ex8, Jannik Presberger
//-----------------------------------------------------------------------------
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <queue>
#include <set>
#include <vector>

constexpr int KEYCODE_ESC = 27;
constexpr int KEYCODE_SPACE = 32;

constexpr float GRAD_MAG_THRESHOLD = 0.7;
constexpr double DELTA_OFFSET = 0.9995;     // delta
constexpr double DELTA_1_OFFSET = 0.99;     // delta'
constexpr double DELTA_3 = 150;             // delta'''

constexpr int NUM_DIFFERENT_OBJECT_POINTS = 5;
// labels are 0, ..., NUM_DIFFERENT_OBJECT_POINTS - 1 for the object points and EPSILON for epsilon
constexpr int EPSILON = -1;

// you can use this cost in place of c'' = infinity
constexpr double INFEASIBLE_COST = 1e6;

enum Status_Code{
    STATUS_CONTINUE,
    STATUS_QUIT_APPLICATION
};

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
    std::cout << "\nTU Dresden, Inf, CV1 Ex8, Jannik Presberger" << std::endl;
    std::cout << "Press Space to continue" << std::endl;
    std::cout << "Press Esc to quit the application" << std::endl;
}

// h(v): the positions of the object points on the unit circle
typedef std::array<cv::Vec2f,NUM_DIFFERENT_OBJECT_POINTS> Object_Points;

// the colors of the object points in the visualization (BGR)
const std::array<cv::Vec3f,NUM_DIFFERENT_OBJECT_POINTS> object_point_colors = {cv::Vec3f(0,0,1),cv::Vec3f(0,1,0),cv::Vec3f(1,0,0),cv::Vec3f(0,1,1),cv::Vec3f(1,0,1)};

// you can freely extend the Image_Point struct.
typedef struct Image_Point{
    int label;              // the object point the image point is assigned to, or EPSILON
    cv::Point2i pos;
    cv::Vec2f grad;         // normalized gradient at pos
    int component_id;       // the component of the image point after greedy joining
}Image_Point;

// draws the image points in the colors of their labels; image points labeled epsilon in gray if draw_epsilon_labels
void draw_all_image_points(cv::Mat& output, const std::vector<Image_Point>& image_points, bool draw_epsilon_labels){

    for(const Image_Point& image_point : image_points){

        if(image_point.label == EPSILON && !draw_epsilon_labels){
            continue;
        }

        cv::Vec3f object_point_color(0.5f,0.5f,0.5f);
        if(image_point.label != EPSILON){
            object_point_color = object_point_colors[image_point.label];
        }

        cv::circle(output,image_point.pos,3,object_point_color,-1);
    }

}

Object_Points fill_object_point_position_array(){

    // Task 3
    // return the positions of the object points on the unit circle.
    Object_Points object_points;

    return object_points;
}

void select_image_points(std::vector<Image_Point>& image_points, const cv::Mat& img){

    // Task 4
    // label the selected image points with EPSILON until task 5 assigns their labels.

}

void optimize_image_point_assignments(const Object_Points& object_points, std::vector<Image_Point>& image_points){

    // Task 5

}

void optimize_pairwise_image_point_assignments(const Object_Points& object_points, std::vector<Image_Point>& image_points){

    // Task 6
    // Greedy joining with relabeling, starting from singletons with the labels of task 5. You can extend your
    // implementation of greedy joining from exercise 7.
    // Store the decomposition in the component_id of every image point: y_{dd'} = 1 (cut) if d and d' are in distinct
    // components, and y_{dd'} = 0 (joined) if they are in the same component.

}

void detect_objects(const std::vector<Image_Point>& image_points, const cv::Mat& img){

    // Task 7
    // you can use cv::fitEllipse(...) and cv::ellipse(...) to fit an ellipse to a set of points and draw it.

}

int main( int argc, char** argv )
{
    help();

    cv::Mat image = cv::imread("../images/plates.png", cv::IMREAD_GRAYSCALE);
    image.convertTo(image,CV_32F,1.0f/255.0f);

    cv::namedWindow("Image",cv::WINDOW_KEEPRATIO);
    cv::imshow("Image", image);

    const Object_Points object_points = fill_object_point_position_array();

    std::vector<Image_Point> image_points;
    select_image_points(image_points,image);
    std::cout << "image points: " << image_points.size() << std::endl;

    cv::Mat image_point_output = cv::Mat::zeros(image.rows,image.cols,CV_32FC3);
    draw_all_image_points(image_point_output,image_points,true);
    cv::namedWindow("Image Points",cv::WINDOW_KEEPRATIO);
    cv::imshow("Image Points", image_point_output);

    if(wait_for_and_process_key_input() == STATUS_QUIT_APPLICATION) return 0;

    optimize_image_point_assignments(object_points,image_points);

    image_point_output = cv::Mat::zeros(image.rows,image.cols,CV_32FC3);
    draw_all_image_points(image_point_output,image_points,false);
    cv::imshow("Image Points", image_point_output);

    if(wait_for_and_process_key_input() == STATUS_QUIT_APPLICATION) return 0;

    optimize_pairwise_image_point_assignments(object_points,image_points);
    detect_objects(image_points,image);

    if(wait_for_and_process_key_input() == STATUS_QUIT_APPLICATION) return 0;

    return 0;
}
