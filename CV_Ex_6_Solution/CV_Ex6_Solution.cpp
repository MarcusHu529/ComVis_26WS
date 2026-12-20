// TU Dresden, Inf, CV1 Ex6, Jannik Presberger
//-----------------------------------------------------------------------------
#include "opencv2/opencv.hpp"
#include <opencv2/highgui.hpp>
#include "opencv2/imgproc/imgproc.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/videoio/videoio.hpp"
#include "opencv2/highgui/highgui.hpp"
#include "opencv2/imgproc/detail/gcgraph.hpp"
#include <iostream>
#include <fstream>
#include <functional>
#include <queue>
#include <vector>
#include <array>

#include <torch/torch.h>

#define KEYCODE_ESC 27
#define KEYCODE_SPACE 32

enum Status_Code{
    STATUS_CONTINUE,
    STATUS_QUIT_APPLICATION
};

static const std::array<cv::Point2i, 4> kNeighborOffsets = {{
    { 0, -1},
    {-1,  0},
    { 1,  0},
    { 0,  1}
}};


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


void smooth_pixel_classification_using_min_st_cut(cv::Mat& unary_costs,cv::Mat& image,float quadratic_cost){

    // task 3

    int vertex_count = image.rows * image.cols;

    int edge_count = 2*((image.cols - 1) * image.rows + (image.rows - 1) * image.cols);

    cv::detail::GCGraph<float> graph(vertex_count,edge_count);

    for(int row = 0; row < image.rows;row++){
        for(int col = 0; col < image.cols;col++){

            // vertices are added in row-major order → id = row * cols + col
            int cur_vertex_id = graph.addVtx();

            float source_weight = 0.0f;
            float sink_weight = 0.0f;


            float unary_cost = unary_costs.at<float>(row,col);

            if(unary_cost < 0.0){
                sink_weight = -unary_cost;
            }else{
                source_weight = unary_cost;
            }

            //std::cout << row << " " << col << " " << cur_vertex_id << " " << unary_cost << " " << sink_weight << " " << source_weight << std::endl;

            graph.addTermWeights(cur_vertex_id,source_weight,sink_weight);

            if(col > 0){
                //std::cout << cur_vertex_id << " " << cur_vertex_id-1 << std::endl;
                graph.addEdges(cur_vertex_id,cur_vertex_id-1,quadratic_cost,quadratic_cost);
            }

            if(row > 0){
                graph.addEdges(cur_vertex_id, cur_vertex_id - image.cols,quadratic_cost,quadratic_cost);
            }

        }
    }

    // task 4
    graph.maxFlow();

    cv::Mat smooth_st_cut_labels = cv::Mat::zeros(image.size(),CV_8U);

    for(int row = 0; row < image.rows;row++){
        for(int col = 0; col < image.cols;col++){

            int vertex_index = col + row * image.cols;

            if(!graph.inSourceSegment(vertex_index)){
                smooth_st_cut_labels.at<uint8_t>(row,col) = 1;
            }
        }
    }

    cv::namedWindow("smooth_st",cv::WINDOW_KEEPRATIO);
    cv::imshow("smooth_st",smooth_st_cut_labels*255);

    cv::waitKey(0);
}

void smooth_pixel_classification_using_local_search(cv::Mat& unary_costs,cv::Mat& image,float quadratic_cost){

   // task 1

    cv::Mat trivial_labels = cv::Mat::zeros(image.size(),CV_8U);
    cv::Mat smooth_labels = cv::Mat::zeros(image.size(),CV_8U);

    std::queue<cv::Point2i> changed_pixels;

    for(int row = 0; row < image.rows; row++){

        for(int col = 0; col < image.cols; col++){

            cv::Point2i pixel(col,row);
            changed_pixels.push(pixel);

            if(unary_costs.at<float>(row,col) < 0.0){
                trivial_labels.at<uint8_t>(row,col) = 1;
                smooth_labels.at<uint8_t>(row,col) = 1;
            }

        }
    }


    while(!changed_pixels.empty()){

        cv::Point2i current_pixel = changed_pixels.front();
        changed_pixels.pop();

        uint8_t pixel_label = smooth_labels.at<uint8_t>(current_pixel.y,current_pixel.x);

        float current_pixel_cost = unary_costs.at<float>(current_pixel.y,current_pixel.x);

        int labels_in_neighborhood = 0;

        std::vector<cv::Point2i> valid_neighbors;

        for (const cv::Point2i& offset : kNeighborOffsets) {
            const cv::Point2i neighbor_pixel = current_pixel + offset;

            if (neighbor_pixel.x >= 0 && neighbor_pixel.y >= 0 &&
                neighbor_pixel.x < image.cols && neighbor_pixel.y < image.rows) {
                labels_in_neighborhood += smooth_labels.at<uint8_t>(neighbor_pixel);
                valid_neighbors.push_back(neighbor_pixel);
            }
        }

        int num_valid_neighbors = (int)valid_neighbors.size();


        int num_different_labels = abs(pixel_label * num_valid_neighbors - labels_in_neighborhood);

        // N_different + N_same = N_valid -> N_different - N_same = 2*N_different - N_valid
        // cost change: if value[v] == 1 then -c[v] - N_different*cq + N_same*cq = -c[v] - (N_different - N_same)*cq = -c[v] - (2*N_different - N_valid)*cq
        // cost change: if value[v] == 0 then +c[v] - (2*N_different - N_valid)*cq
        // we count 'rewards' when swapping the labels so 'minus the cost change'
        float cost_change = (2*pixel_label - 1) * current_pixel_cost  + (2 * num_different_labels - num_valid_neighbors) * quadratic_cost;

        // improvement
        if(cost_change > 0.0){
            smooth_labels.at<uint8_t>(current_pixel.y,current_pixel.x) = 1 - pixel_label;

            for(cv::Point2i neighbor : valid_neighbors){
                changed_pixels.push(neighbor);
            }
        }
    }

    cv::namedWindow("trivial",cv::WINDOW_KEEPRATIO);
    cv::imshow("trivial",trivial_labels*255);

    cv::namedWindow("smooth",cv::WINDOW_KEEPRATIO);
    cv::imshow("smooth",smooth_labels*255);

}

// you can use this function to write a torch tensor to a csv file.
void write_torch_tensor_as_csv(torch::Tensor& t){

    int cols = t.sizes()[0];
    int rows = t.sizes()[1];

    cv::Mat output_img = cv::Mat::zeros(rows,cols,CV_32F);

    std::ofstream outfile;

    outfile.open("costs.csv");

    for(int row = 0; row < rows; row++){
        for(int col = 0; col < cols; col++){
            output_img.at<float>(row,col) = t[col][row].item().toFloat();
            outfile << t[col][row].item().toFloat();

            if(col < cols - 1){
                outfile << ",";
            }
        }
        outfile << std::endl;
    }

    outfile.close();

}

void load_mat_from_csv(std::string image_name, cv::Mat& cost_matrix){

    cost_matrix = cv::Mat::zeros(128,128,CV_32F);

    std::ifstream input_file;
    input_file.open(image_name);

    if(input_file.fail()){
        std::cout << "Failed to open: " << image_name << std::endl;
        return;
    }

    const int linebuffer_size = 1 << 16;
    //char line_buffer[linebuffer_size];

    char* line_buffer = (char*)malloc(sizeof(char) * linebuffer_size);

    char* first_token;
    char delimiter[] = ",";

    int current_col = 0;

    while(!input_file.eof()){
        int current_row = 0;
        input_file.getline(line_buffer,linebuffer_size);

        first_token = strtok(line_buffer, delimiter);

        while(first_token != NULL){
            cost_matrix.at<float>(current_row,current_col) = atof(first_token);
            current_row++;

            first_token = strtok(NULL,delimiter);
        }

        current_col++;

    }
    input_file.close();

    free(line_buffer);

}

int main( int argc, char** argv )
{

    float quadratic_cost = 3.0;

    cv::Mat test_image = cv::imread((char*)"../images/flower_test_noise.png",cv::IMREAD_COLOR);
    test_image.convertTo(test_image,CV_32FC3,1.0f/255.0f);

    cv::Mat cost_matrix;
    load_mat_from_csv("../images/costs.csv",cost_matrix);

    cv::namedWindow("Costs",cv::WINDOW_KEEPRATIO);
    cv::imshow("Costs",cost_matrix);

    wait_for_and_process_key_input();

    smooth_pixel_classification_using_local_search(cost_matrix,test_image,quadratic_cost);

    smooth_pixel_classification_using_min_st_cut(cost_matrix,test_image,quadratic_cost);


    return 0;

}

/*
template <class TWeight> class GCGraph
{
public:
    GCGraph();
    GCGraph(unsigned int vtxCount, unsigned int edgeCount);
    ~GCGraph();
    void create(unsigned int vtxCount, unsigned int edgeCount);
    int addVtx();
    void addEdges(int i, int j, TWeight w, TWeight revw);
    void addTermWeights(int i, TWeight sourceW, TWeight sinkW);
    TWeight maxFlow();
    bool inSourceSegment(int i);
private:
    class Vtx
    {
    public:
        Vtx* next; // initialized and used in maxFlow() only
        int parent;
        int first;
        int ts;
        int dist;
        TWeight weight;
        uchar t;
    };
    class Edge
    {
    public:
        int dst;
        int next;
        TWeight weight;
    };

    std::vector<Vtx> vtcs;
    std::vector<Edge> edges;
    TWeight flow;
};

template <class TWeight>
GCGraph<TWeight>::GCGraph()
{
    flow = 0;
}
template <class TWeight>
GCGraph<TWeight>::GCGraph(unsigned int vtxCount, unsigned int edgeCount)
{
    create(vtxCount, edgeCount);
}
template <class TWeight>
GCGraph<TWeight>::~GCGraph()
{
}
template <class TWeight>
void GCGraph<TWeight>::create(unsigned int vtxCount, unsigned int edgeCount)
{
    vtcs.reserve(vtxCount);
    edges.reserve(edgeCount + 2);
    flow = 0;
}

template <class TWeight>
int GCGraph<TWeight>::addVtx()
{
    Vtx v;
    memset(&v, 0, sizeof(Vtx));
    vtcs.push_back(v);
    return (int)vtcs.size() - 1;
}

template <class TWeight>
void GCGraph<TWeight>::addEdges(int i, int j, TWeight w, TWeight revw)
{
    CV_Assert(i >= 0 && i < (int)vtcs.size());
    CV_Assert(j >= 0 && j < (int)vtcs.size());
    CV_Assert(w >= 0 && revw >= 0);
    CV_Assert(i != j);

    if (!edges.size())
        edges.resize(2);

    std::cout << "added edge : " << i << " to: " << j << " with capacity: " << w  << "/" << revw<< std::endl;

    Edge fromI, toI;
    fromI.dst = j;
    fromI.next = vtcs[i].first;
    fromI.weight = w;
    vtcs[i].first = (int)edges.size();
    edges.push_back(fromI);

    toI.dst = i;
    toI.next = vtcs[j].first;
    toI.weight = revw;
    vtcs[j].first = (int)edges.size();
    edges.push_back(toI);
}

template <class TWeight>
void GCGraph<TWeight>::addTermWeights(int i, TWeight sourceW, TWeight sinkW)
{
    CV_Assert(i >= 0 && i < (int)vtcs.size());

    TWeight dw = vtcs[i].weight;
    if (dw > 0)
        sourceW += dw;
    else
        sinkW -= dw;
    flow += (sourceW < sinkW) ? sourceW : sinkW;
    vtcs[i].weight = sourceW - sinkW;
}

template <class TWeight>
TWeight GCGraph<TWeight>::maxFlow()
{
    const int TERMINAL = -1, ORPHAN = -2;
    Vtx stub, * nilNode = &stub, * first = nilNode, * last = nilNode;
    int curr_ts = 0;
    stub.next = nilNode;
    Vtx* vtxPtr = &vtcs[0];
    Edge* edgePtr = &edges[0];

    std::vector<Vtx*> orphans;

    // initialize the active queue and the graph vertices
    for (int i = 0; i < (int)vtcs.size(); i++)
    {
        Vtx* v = vtxPtr + i;
        v->ts = 0;
        if (v->weight != 0)
        {
            last = last->next = v;
            v->dist = 1;
            v->parent = TERMINAL;
            v->t = v->weight < 0;
        }
        else
            v->parent = 0;
    }
    first = first->next;
    last->next = nilNode;
    nilNode->next = 0;

    // run the search-path -> augment-graph -> restore-trees loop
    for (;;)
    {
        Vtx* v, * u;
        int e0 = -1, ei = 0, ej = 0;
        TWeight minWeight, weight;
        uchar vt;

        // grow S & T search trees, find an edge connecting them
        while (first != nilNode)
        {
            v = first;
            if (v->parent)
            {
                vt = v->t;
                for (ei = v->first; ei != 0; ei = edgePtr[ei].next)
                {
                    if (edgePtr[ei ^ vt].weight == 0)
                        continue;
                    u = vtxPtr + edgePtr[ei].dst;
                    if (!u->parent)
                    {
                        u->t = vt;
                        u->parent = ei ^ 1;
                        u->ts = v->ts;
                        u->dist = v->dist + 1;
                        if (!u->next)
                        {
                            u->next = nilNode;
                            last = last->next = u;
                        }
                        continue;
                    }

                    if (u->t != vt)
                    {
                        e0 = ei ^ vt;
                        break;
                    }

                    if (u->dist > v->dist + 1 && u->ts <= v->ts)
                    {
                        // reassign the parent
                        u->parent = ei ^ 1;
                        u->ts = v->ts;
                        u->dist = v->dist + 1;
                    }
                }
                if (e0 > 0)
                    break;
            }
            // exclude the vertex from the active list
            first = first->next;
            v->next = 0;
        }

        if (e0 <= 0)
            break;

        // find the minimum edge weight along the path
        minWeight = edgePtr[e0].weight;
        CV_Assert(minWeight > 0);
        // k = 1: source tree, k = 0: destination tree
        for (int k = 1; k >= 0; k--)
        {
            for (v = vtxPtr + edgePtr[e0 ^ k].dst;; v = vtxPtr + edgePtr[ei].dst)
            {
                if ((ei = v->parent) < 0)
                    break;
                weight = edgePtr[ei ^ k].weight;
                minWeight = MIN(minWeight, weight);
                CV_Assert(minWeight > 0);
            }
            weight = fabs(v->weight);
            minWeight = MIN(minWeight, weight);
            CV_Assert(minWeight > 0);
        }

        // modify weights of the edges along the path and collect orphans
        edgePtr[e0].weight -= minWeight;
        edgePtr[e0 ^ 1].weight += minWeight;
        flow += minWeight;

        // k = 1: source tree, k = 0: destination tree
        for (int k = 1; k >= 0; k--)
        {
            for (v = vtxPtr + edgePtr[e0 ^ k].dst;; v = vtxPtr + edgePtr[ei].dst)
            {
                if ((ei = v->parent) < 0)
                    break;
                edgePtr[ei ^ (k ^ 1)].weight += minWeight;
                if ((edgePtr[ei ^ k].weight -= minWeight) == 0)
                {
                    orphans.push_back(v);
                    v->parent = ORPHAN;
                }
            }

            v->weight = v->weight + minWeight * (1 - k * 2);
            if (v->weight == 0)
            {
                orphans.push_back(v);
                v->parent = ORPHAN;
            }
        }

        // restore the search trees by finding new parents for the orphans
        curr_ts++;
        while (!orphans.empty())
        {
            Vtx* v2 = orphans.back();
            orphans.pop_back();

            int d, minDist = INT_MAX;
            e0 = 0;
            vt = v2->t;

            for (ei = v2->first; ei != 0; ei = edgePtr[ei].next)
            {
                if (edgePtr[ei ^ (vt ^ 1)].weight == 0)
                    continue;
                u = vtxPtr + edgePtr[ei].dst;
                if (u->t != vt || u->parent == 0)
                    continue;
                // compute the distance to the tree root
                for (d = 0;; )
                {
                    if (u->ts == curr_ts)
                    {
                        d += u->dist;
                        break;
                    }
                    ej = u->parent;
                    d++;
                    if (ej < 0)
                    {
                        if (ej == ORPHAN)
                            d = INT_MAX - 1;
                        else
                        {
                            u->ts = curr_ts;
                            u->dist = 1;
                        }
                        break;
                    }
                    u = vtxPtr + edgePtr[ej].dst;
                }

                // update the distance
                if (++d < INT_MAX)
                {
                    if (d < minDist)
                    {
                        minDist = d;
                        e0 = ei;
                    }
                    for (u = vtxPtr + edgePtr[ei].dst; u->ts != curr_ts; u = vtxPtr + edgePtr[u->parent].dst)
                    {
                        u->ts = curr_ts;
                        u->dist = --d;
                    }
                }
            }

            if ((v2->parent = e0) > 0)
            {
                v2->ts = curr_ts;
                v2->dist = minDist;
                continue;
            }

            // no parent is found
            v2->ts = 0;
            for (ei = v2->first; ei != 0; ei = edgePtr[ei].next)
            {
                u = vtxPtr + edgePtr[ei].dst;
                ej = u->parent;
                if (u->t != vt || !ej)
                    continue;
                if (edgePtr[ei ^ (vt ^ 1)].weight && !u->next)
                {
                    u->next = nilNode;
                    last = last->next = u;
                }
                if (ej > 0 && vtxPtr + edgePtr[ej].dst == v2)
                {
                    orphans.push_back(u);
                    u->parent = ORPHAN;
                }
            }
        }
    }
    return flow;
}

template <class TWeight>
bool GCGraph<TWeight>::inSourceSegment(int i)
{
    CV_Assert(i >= 0 && i < (int)vtcs.size());

    std::cout << i << " " << (int)vtcs[i].t << std::endl;
    return vtcs[i].t == 0;
}
*/