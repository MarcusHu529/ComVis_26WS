// TU Dresden, Inf, CV1 Ex7, Jannik Presberger
//-----------------------------------------------------------------------------
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <andres/graph/grid-graph.hxx>
#include <andres/partition.hxx>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <vector>

using andres::graph::GridGraph;

#define KEYCODE_ESC 27
#define KEYCODE_SPACE 32

#define COST_OFFSET 0.1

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
    std::cout << "\nTU Dresden, Inf, CV1 Ex7" << std::endl;
    std::cout << "Press Space to continue" << std::endl;
    std::cout << "Press Esc to quit the application" << std::endl;
}

// Edge costs c_e for the edges e of the pixel grid graph: positive costs favour joining
// the two pixels, negative costs favour cutting the edge between them.
void fill_edge_cost_vector(std::vector<float>& edge_costs, const cv::Mat& image, float cost_offset){

    cv::Mat d_x_filter = (cv::Mat_<float>(1,3) << 1.0f, 0.0f, -1.0f);
    cv::Mat d_y_filter = (cv::Mat_<float>(3,1) << 1.0f, 0.0f, -1.0f);

    cv::Mat d_x, d_y;

    cv::filter2D(image,d_x,CV_32F,d_x_filter,cv::Point(-1,-1),0.0,cv::BORDER_REFLECT);
    cv::filter2D(image,d_y,CV_32F,d_y_filter,cv::Point(-1,-1),0.0,cv::BORDER_REFLECT);

    // edge indices of the andres::graph::GridGraph: first all horizontal edges, then all vertical edges
    int total_num_horiz_edges = image.rows * (image.cols - 1);

    for(int row = 0; row < image.rows; row++){
        for(int col = 0; col < image.cols; col++){

            if(col < image.cols - 1){
                int horiz_edge_index = col + row * (image.cols - 1);
                edge_costs[horiz_edge_index] = -std::min(std::fabs(d_x.at<float>(row,col)),std::fabs(d_x.at<float>(row,col+1))) + cost_offset;
            }

            if(row < image.rows - 1){
                int verti_edge_index = total_num_horiz_edges + row * image.cols + col;
                edge_costs[verti_edge_index] = -std::min(std::fabs(d_y.at<float>(row,col)),std::fabs(d_y.at<float>(row+1,col))) + cost_offset;
            }

        }
    }

}

// Greedy joining (see lecture): starting from the finest decomposition, repeatedly join the
// pair {B,C} of neighbouring components that decreases the objective value the most, i.e.
//   phi(y^{join_BC[Pi]}) - phi(y^Pi) = - sum of c_bc over all edges {b,c} with b in B, c in C,
// as long as this difference is negative.
// Returns for every vertex (pixel) v the index of its component, a number in {0, ..., n-1}
// where n is the number of vertices.
std::vector<std::size_t> greedy_joining(const GridGraph<>& grid, const std::vector<float>& edge_costs){

    const std::size_t n = grid.numberOfVertices();

    // Task 5
    // Implement the greedy-joining algorithm. Useful member functions of the grid graph are
    // numberOfVertices(), numberOfEdges() and vertexOfEdge(e, j) for j in {0, 1}.

    // finest decomposition: every pixel is a component of its own
    std::vector<std::size_t> component_of(n);
    for(std::size_t v = 0; v < n; v++){
        component_of[v] = v;
    }
    return component_of;
}

// Objective value phi(y) = sum of the costs of all cut edges
double objective_value(const GridGraph<>& grid, const std::vector<float>& edge_costs, const std::vector<std::size_t>& component_of){

    double phi = 0.0;

    for(std::size_t e = 0; e < grid.numberOfEdges(); e++){
        if(component_of[grid.vertexOfEdge(e,0)] != component_of[grid.vertexOfEdge(e,1)]){
            phi += edge_costs[e];
        }
    }

    return phi;
}

void color_components_of_image(const cv::Mat& image, const std::vector<std::size_t>& component_of){

    std::random_device rd;
    std::mt19937 random_engine(rd());
    std::uniform_real_distribution<float> uniform_distribution(0.0f, 1.0f);

    // one random color per component, indexed by the component index
    std::vector<cv::Vec3f> colors(component_of.size());
    for(cv::Vec3f& color : colors){
        color = cv::Vec3f(uniform_distribution(random_engine),uniform_distribution(random_engine),uniform_distribution(random_engine));
    }

    cv::Mat color_comp_image = cv::Mat::zeros(image.size(),CV_32FC3);

    for(std::size_t v = 0; v < component_of.size(); v++){
        color_comp_image.at<cv::Vec3f>(v / image.cols, v % image.cols) = colors[component_of[v]];
    }

    cv::namedWindow("Components",cv::WINDOW_KEEPRATIO);
    cv::imshow("Components",color_comp_image);

}

int main( int argc, char** argv )
{
    help();

    cv::Mat image = cv::imread("../images/flowers_segmentation.png", cv::IMREAD_GRAYSCALE);
    image.convertTo(image,CV_32F,1.0f/255.0f);

    cv::namedWindow( "Image",cv::WINDOW_KEEPRATIO);
    cv::imshow( "Image", image );

    GridGraph<> grid({(std::size_t)image.cols,(std::size_t)image.rows});

    std::vector<float> edge_costs(grid.numberOfEdges());
    fill_edge_cost_vector(edge_costs,image,COST_OFFSET);

    // Task 5
    std::vector<std::size_t> component_of = greedy_joining(grid,edge_costs);

    const std::size_t number_of_components = std::set<std::size_t>(component_of.begin(),component_of.end()).size();
    std::cout << "greedy joining: " << number_of_components << " components, objective value "
              << objective_value(grid,edge_costs,component_of) << std::endl;

    color_components_of_image(image,component_of);

    if(wait_for_and_process_key_input() == STATUS_QUIT_APPLICATION) return 0;

    return 0;

}
