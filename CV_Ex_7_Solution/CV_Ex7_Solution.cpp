// TU Dresden, Inf, CV1 Ex7, Jannik Presberger
//-----------------------------------------------------------------------------
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <andres/graph/grid-graph.hxx>
#include <andres/graph/multicut/greedy-additive.hxx>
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
void fill_edge_cost_vector(std::vector<float>& edge_costs, const GridGraph<>& grid, const cv::Mat& image, float cost_offset){

    cv::Mat d_x_filter = (cv::Mat_<float>(1,3) << 1.0f, 0.0f, -1.0f);
    cv::Mat d_y_filter = (cv::Mat_<float>(3,1) << 1.0f, 0.0f, -1.0f);

    cv::Mat d_x, d_y;

    cv::filter2D(image,d_x,CV_32F,d_x_filter,cv::Point(-1,-1),0.0,cv::BORDER_REFLECT);
    cv::filter2D(image,d_y,CV_32F,d_y_filter,cv::Point(-1,-1),0.0,cv::BORDER_REFLECT);

    // vertex coordinates of the grid graph are (x, y) = (col, row)
    for(std::size_t row = 0; row < (std::size_t)image.rows; row++){
        for(std::size_t col = 0; col < (std::size_t)image.cols; col++){

            const std::size_t v = grid.vertex({col,row});

            if(col + 1 < (std::size_t)image.cols){
                const std::size_t e = grid.findEdge(v,grid.vertex({col+1,row})).second;
                edge_costs[e] = -std::min(std::fabs(d_x.at<float>(row,col)),std::fabs(d_x.at<float>(row,col+1))) + cost_offset;
            }

            if(row + 1 < (std::size_t)image.rows){
                const std::size_t e = grid.findEdge(v,grid.vertex({col,row+1})).second;
                edge_costs[e] = -std::min(std::fabs(d_y.at<float>(row,col)),std::fabs(d_y.at<float>(row+1,col))) + cost_offset;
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

    // neighbours[B][C] = sum of the costs of all edges between the components B and C.
    // Components are identified by one of their vertices. When two components are joined,
    // the edges they have to a common neighbour are contracted into one edge with the summed cost.
    std::vector<std::map<std::size_t, float>> neighbours(n);
    for(std::size_t e = 0; e < grid.numberOfEdges(); e++){
        const std::size_t v = grid.vertexOfEdge(e,0);
        const std::size_t w = grid.vertexOfEdge(e,1);
        neighbours[v][w] += edge_costs[e];
        neighbours[w][v] += edge_costs[e];
    }

    // Candidate joins, ordered such that the largest summed cost is on top. The version of a
    // component is increased whenever it is joined; candidates with outdated versions are skipped.
    struct Candidate{
        float cost;
        std::size_t b, c;
        std::size_t version_b, version_c;
    };
    auto less = [](const Candidate& lhs, const Candidate& rhs){ return lhs.cost < rhs.cost; };
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(less)> queue(less);
    std::vector<std::size_t> version(n,0);

    for(std::size_t b = 0; b < n; b++){
        for(const auto& [c, cost] : neighbours[b]){
            if(b < c && cost > 0.0f){
                queue.push({cost, b, c, 0, 0});
            }
        }
    }

    andres::Partition<std::size_t> partition(n);

    while(!queue.empty()){

        const Candidate best = queue.top();
        queue.pop();

        if(best.version_b != version[best.b] || best.version_c != version[best.c]){
            continue; // one of the components has been joined since this candidate was pushed
        }

        // join C into B, merging the smaller neighbour map into the larger one
        std::size_t b = best.b;
        std::size_t c = best.c;
        if(neighbours[b].size() < neighbours[c].size()){
            std::swap(b,c);
        }

        partition.merge(b,c);
        neighbours[b].erase(c);

        for(const auto& [d, cost] : neighbours[c]){
            if(d == b){
                continue;
            }
            neighbours[d].erase(c);
            neighbours[b][d] += cost; // the edges between C and D now lie between B and D
            neighbours[d][b] = neighbours[b][d];
        }
        neighbours[c].clear();

        version[b]++;
        version[c]++;

        // the summed costs between B and its neighbours may have changed
        for(const auto& [d, cost] : neighbours[b]){
            if(cost > 0.0f){
                queue.push({cost, b, d, version[b], version[d]});
            }
        }
    }

    std::vector<std::size_t> component_of(n);
    for(std::size_t v = 0; v < n; v++){
        component_of[v] = partition.find(v);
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

void color_components_of_image(const cv::Mat& image, const std::vector<std::size_t>& component_of, const GridGraph<>& grid){

    std::random_device rd;
    std::mt19937 random_engine(rd());
    std::uniform_real_distribution<float> uniform_distribution(0.0f, 1.0f);

    // one random color per component, indexed by the component index
    std::vector<cv::Vec3f> colors(component_of.size());
    for(cv::Vec3f& color : colors){
        color = cv::Vec3f(uniform_distribution(random_engine),uniform_distribution(random_engine),uniform_distribution(random_engine));
    }

    cv::Mat color_comp_image = cv::Mat::zeros(image.size(),CV_32FC3);

    GridGraph<>::VertexCoordinate coordinate; // (x, y) = (col, row)
    for(std::size_t v = 0; v < component_of.size(); v++){
        grid.vertex(v,coordinate);
        color_comp_image.at<cv::Vec3f>(coordinate[1], coordinate[0]) = colors[component_of[v]];
    }

    cv::namedWindow("Components",cv::WINDOW_KEEPRATIO);
    cv::imshow("Components",color_comp_image);

}

void color_cut_edges(const cv::Mat& image, const std::vector<std::size_t>& edge_labels, const GridGraph<>& grid){

    cv::Mat img_with_cuts;
    cv::cvtColor(image,img_with_cuts,cv::COLOR_GRAY2BGR);

    const cv::Vec3f cut_color(0.0f,0.0f,1.0f);
    GridGraph<>::VertexCoordinate coordinate; // (x, y) = (col, row)

    for(std::size_t e = 0; e < edge_labels.size(); e++){

        if(edge_labels[e]){

            for(int j = 0; j <= 1; j++){
                grid.vertex(grid.vertexOfEdge(e,j),coordinate);
                img_with_cuts.at<cv::Vec3f>(coordinate[1], coordinate[0]) = cut_color;
            }

        }

    }

    cv::namedWindow("Cut edges", cv::WINDOW_KEEPRATIO);
    cv::imshow("Cut edges", img_with_cuts);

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
    fill_edge_cost_vector(edge_costs,grid,image,COST_OFFSET);

    // Task 5
    std::vector<std::size_t> component_of = greedy_joining(grid,edge_costs);

    const std::size_t number_of_components = std::set<std::size_t>(component_of.begin(),component_of.end()).size();
    std::cout << "greedy joining: " << number_of_components << " components, objective value "
              << objective_value(grid,edge_costs,component_of) << std::endl;

    color_components_of_image(image,component_of,grid);

    // reference: greedy additive edge contraction of the andres graph library
    std::vector<std::size_t> edge_labels(grid.numberOfEdges(),1);
    andres::graph::multicut::greedyAdditiveEdgeContraction(grid,edge_costs,edge_labels);

    double reference_objective_value = 0.0;
    for(std::size_t e = 0; e < edge_labels.size(); e++){
        if(edge_labels[e]){
            reference_objective_value += edge_costs[e];
        }
    }
    std::cout << "andres greedy additive edge contraction: objective value " << reference_objective_value << std::endl;

    color_cut_edges(image,edge_labels,grid);

    if(wait_for_and_process_key_input() == STATUS_QUIT_APPLICATION) return 0;

    return 0;

}
