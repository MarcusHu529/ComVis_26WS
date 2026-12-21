// TU Dresden, Inf, CV1 Ex5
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

#include <torch/torch.h>

#define KEYCODE_ESC 27
#define KEYCODE_SPACE 32

enum Status_Code{
    STATUS_CONTINUE,
    STATUS_QUIT_APPLICATION
};

#define NEIGHBORHOOD_RADIUS 0
#define NEIGHBORHOOD_SIZE ((NEIGHBORHOOD_RADIUS<<1) + 1)
#define NUM_CHANNELS 3

#define LOG2e 1.44269504089
#define SIGMA 5.0
#define EPSILON 0.001f

//to every pixel s we assign an attribute vector x_s consisting of the NUM_CHANNELS-many color values of the pixels in the NEIGHBORHOOD_SIZExNEIGHBORHOOD_SIZE neighborhood of the pixel.
//we add one additional attribute which we will always set to 1 in order to be able learn a linear function which can have an offset   
#define ATTRIBUTE_VECTOR_SIZE (NEIGHBORHOOD_SIZE * NEIGHBORHOOD_SIZE * NUM_CHANNELS + 1)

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
	std::cout << "\nTU Dresden, Inf, CV1 Ex5" << std::endl;
    std::cout << "Press Space to continue" << std::endl;
    std::cout << "Press Esc to quit the application" << std::endl;
}

int get_flat_pixel_index(int row, int col, int total_num_cols){
    return col + row * total_num_cols;
}

void calculate_linear_function_output(const cv::Mat* X, const cv::Mat& weights, cv::Mat& Y_pred){

    for(int row = 0; row < Y_pred.rows;row++){
        for(int col = 0; col < Y_pred.cols;col++){

            int flat_pixel_index = get_flat_pixel_index(row,col,Y_pred.cols);

            Y_pred.at<float>(row,col) = weights.dot(X[flat_pixel_index]);
        }
    }
}

float calculate_objective_function(const cv::Mat* X, const cv::Mat& weights, const cv::Mat& Y_pred, const cv::Mat& Y_label){

    float total_loss = 0.0;

    for(int row = 0; row < Y_pred.rows;row++){
        for(int col = 0; col < Y_pred.cols;col++){

            total_loss += -Y_label.at<float>(row,col) * Y_pred.at<float>(row,col) + log(1 + exp(Y_pred.at<float>(row,col)));
        }
    }

    total_loss /= (float)(Y_pred.rows * Y_pred.cols);

    // we ignore the regularizer in this exercise
    //total_loss += 1.0/(2 * SIGMA *SIGMA) * weights.dot(weights);

    return total_loss;

}

cv::Mat compute_grad(const cv::Mat* X, const cv::Mat& weights, const cv::Mat& Y_pred, const cv::Mat& Y_label){

    cv::Mat grad = cv::Mat::zeros(weights.size(),CV_32F);

    for(int i = 0; i < ATTRIBUTE_VECTOR_SIZE;i++){

        for(int row = 0; row < Y_pred.rows;row++){
            for(int col = 0; col < Y_pred.cols;col++){

                int flat_pixel_index = get_flat_pixel_index(row,col,Y_pred.cols);

                // we have a linear function <x,theta> hence the derivative of that function with respect to a coeff theta_i is simply the value x_i
                float df_dweight = X[flat_pixel_index].at<float>(0,i);

                grad.at<float>(0,i) += -Y_label.at<float>(row,col) * df_dweight + df_dweight/(exp(-Y_pred.at<float>(row,col)) + 1) ;
            }
        }

        grad.at<float>(0,i) /= (float)(Y_pred.rows * Y_pred.cols);

        // we ignore the regularizer in this exercise
        //grad.at<float>(0,i) += 1.0 / (SIGMA * SIGMA) * weights.at<float>(0,i);

    }

    return grad;

}

void get_pixel_pos_with_reflection(int& col, int& row, int total_cols, int total_rows){

    if(col < 0){col = -col - 1;}
    if(col >= total_cols){ col = col - (col - total_cols + 1);}

    if(row < 0){row = -row - 1;}
    if(row >= total_rows){ row = row - (row - total_rows + 1);}

}

cv::Mat* calculate_feature_vectors(cv::Mat& input_image){

    // This function constructs the feature vector x for each pixel s in the image.
    // This feature vector contains the colors values of the neighboring pixels in the NEIGHBORHOOD_SIZE x NEIGHBORHOOD_SIZE neighborhood of the pixel

    int num_pixels = input_image.rows * input_image.cols;

    cv::Mat* feature_vectors = new cv::Mat[num_pixels];

    for(int row = 0; row < input_image.rows;row++){
        for(int col = 0; col < input_image.cols;col++){

            int flat_pixel_index = get_flat_pixel_index(row,col,input_image.cols); 
            feature_vectors[flat_pixel_index] = cv::Mat::ones(1,ATTRIBUTE_VECTOR_SIZE,CV_32F);

            for(int local_row = -NEIGHBORHOOD_RADIUS; local_row <= NEIGHBORHOOD_RADIUS; local_row++){
                for(int local_col = -NEIGHBORHOOD_RADIUS; local_col <= NEIGHBORHOOD_RADIUS; local_col++){
                    int neighbor_row = row + local_row;
                    int neighbor_col = col + local_col;

                    get_pixel_pos_with_reflection(neighbor_col,neighbor_row,input_image.cols,input_image.rows);

                    int flat_neighbor_index = (local_row + NEIGHBORHOOD_RADIUS) * NEIGHBORHOOD_SIZE + (local_col + NEIGHBORHOOD_RADIUS);
                    flat_neighbor_index *= NUM_CHANNELS;

                    feature_vectors[flat_pixel_index].at<float>(0,flat_neighbor_index) = input_image.at<cv::Vec3f>(neighbor_row,neighbor_col)[0];
                    feature_vectors[flat_pixel_index].at<float>(0,flat_neighbor_index + 1) = input_image.at<cv::Vec3f>(neighbor_row,neighbor_col)[1];
                    feature_vectors[flat_pixel_index].at<float>(0,flat_neighbor_index + 2) = input_image.at<cv::Vec3f>(neighbor_row,neighbor_col)[2];
                }   
            }
        }
    }

    return feature_vectors;

} 

torch::Tensor calculate_feature_vectors_as_torch_tensors(cv::Mat& input_image){

    torch::Tensor feature_vectors = torch::ones({input_image.cols*input_image.rows,ATTRIBUTE_VECTOR_SIZE});

    for(int row = 0; row < input_image.rows;row++){
        for(int col = 0; col < input_image.cols;col++){

            int flat_pixel_index = get_flat_pixel_index(row,col,input_image.cols); 

            for(int local_row = -NEIGHBORHOOD_RADIUS; local_row <= NEIGHBORHOOD_RADIUS; local_row++){
                for(int local_col = -NEIGHBORHOOD_RADIUS; local_col <= NEIGHBORHOOD_RADIUS; local_col++){
                    int neighbor_row = row + local_row;
                    int neighbor_col = col + local_col;

                    get_pixel_pos_with_reflection(neighbor_col,neighbor_row,input_image.cols,input_image.rows);

                    int flat_neighbor_index = (local_row + NEIGHBORHOOD_RADIUS) * NEIGHBORHOOD_SIZE + (local_col + NEIGHBORHOOD_RADIUS);
                    flat_neighbor_index *= NUM_CHANNELS;

                    feature_vectors[flat_pixel_index][flat_neighbor_index] = input_image.at<cv::Vec3f>(neighbor_row,neighbor_col)[0];
                    feature_vectors[flat_pixel_index][flat_neighbor_index + 1] = input_image.at<cv::Vec3f>(neighbor_row,neighbor_col)[1];
                    feature_vectors[flat_pixel_index][flat_neighbor_index + 2] = input_image.at<cv::Vec3f>(neighbor_row,neighbor_col)[2];
                }   
            }
        }
    }

    return feature_vectors;
}

torch::Tensor create_torch_labels_from_label_image(cv::Mat& Y){

    torch::Tensor labels = torch::zeros(Y.cols * Y.rows);

    for(int row = 0; row < Y.rows;row++){
        for(int col = 0; col < Y.cols;col++){

            int flat_pixel_index = get_flat_pixel_index(row,col,Y.cols); 

            labels[flat_pixel_index] = Y.at<float>(row,col);
        }
    }

    return labels;
}


struct LinearModuleImpl : torch::nn::Module{
    LinearModuleImpl(int feature_vector_size) : linear(torch::nn::Linear(torch::nn::LinearOptions(feature_vector_size,1).bias(false))), sigmoid(torch::nn::Sigmoid()){ //linear(register_module("linear",torch::nn::Linear(torch::nn::LinearOptions(feature_vector_size,1).bias(false)))){ 
        register_module("linear",linear);
        register_module("sigmoid",sigmoid);
    }

    torch::Tensor forward(const torch::Tensor& X){
        //task 3
        torch::Tensor scores = linear->forward(X);
        torch::Tensor probabilities = sigmoid->forward(scores);
        return probabilities.squeeze(1);
    }

    torch::nn::Sigmoid sigmoid;
    torch::nn::Linear linear;
};
TORCH_MODULE(LinearModule);

struct FeedForwardModuleImpl : torch::nn::Module {
    FeedForwardModuleImpl(int feature_vector_size, int hidden_size)
        : linear1(torch::nn::Linear(feature_vector_size, hidden_size)),
          relu(torch::nn::ReLU()),
          linear2(torch::nn::Linear(hidden_size, 1)),
          sigmoid(torch::nn::Sigmoid()) {
        register_module("linear1", linear1);
        register_module("relu", relu);
        register_module("linear2", linear2);
        register_module("sigmoid", sigmoid);
    }

    torch::Tensor forward(const torch::Tensor& X) {
        torch::Tensor hidden = linear1->forward(X);
        hidden = relu->forward(hidden);
        torch::Tensor output = linear2->forward(hidden);
        output = sigmoid->forward(output);
        return output.squeeze(1);
    }

    torch::nn::Linear linear1;
    torch::nn::ReLU relu;
    torch::nn::Linear linear2;
    torch::nn::Sigmoid sigmoid;
};
TORCH_MODULE(FeedForwardModule);

struct Conv2DMaxPoolModuleImpl : torch::nn::Module {
    Conv2DMaxPoolModuleImpl(int num_input_channels, int num_output_channels, int kernel_size)
        : conv_layer(torch::nn::Conv2d(torch::nn::Conv2dOptions(num_input_channels, num_output_channels, kernel_size).padding(kernel_size / 2))),
          max_pool(torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).padding(1))) {
        register_module("conv_layer", conv_layer);
        register_module("max_pool", max_pool);
    }

    torch::Tensor forward(const torch::Tensor& X) {
        torch::Tensor conv_output = conv_layer->forward(X);
        torch::Tensor activated_output = torch::tanh(conv_output);
        torch::Tensor pooled_output = max_pool->forward(activated_output);
        return pooled_output;
    }

    torch::nn::Conv2d conv_layer;
    torch::nn::MaxPool2d max_pool;
};
TORCH_MODULE(Conv2DMaxPoolModule);

struct CNNSegModuleImpl : torch::nn::Module {
    CNNSegModuleImpl(int window_size, int kernel_size)
        : conv_2d_layer_1(Conv2DMaxPoolModule(3, 32, kernel_size)),
          conv_2d_layer_2(Conv2DMaxPoolModule(32, 64, kernel_size)),
          fully_connected_1(torch::nn::Linear(
              64 * size_after_pooling(window_size) * size_after_pooling(window_size), 1)) {
        register_module("conv_2d_layer_1", conv_2d_layer_1);
        register_module("conv_2d_layer_2", conv_2d_layer_2);
        register_module("fully_connected_1", fully_connected_1);
    }

    static int size_after_pooling(int window_size) {
        int size = window_size;
        for (int layer = 0; layer < 2; layer++) {
            size = size / 2 + 1;
        }
        return size;
    }

    torch::Tensor forward(const torch::Tensor& X) {
        torch::Tensor output = conv_2d_layer_1->forward(X);
        output = conv_2d_layer_2->forward(output);
        output = output.flatten(1);
        output = fully_connected_1->forward(output);
        output = torch::sigmoid(output);
        return output.squeeze(1);
    }

    Conv2DMaxPoolModule conv_2d_layer_1;
    Conv2DMaxPoolModule conv_2d_layer_2;
    torch::nn::Linear fully_connected_1;
};
TORCH_MODULE(CNNSegModule);

torch::Tensor create_patch_tensors(const cv::Mat& input_image, int window_size) {
    int r = window_size / 2;
    cv::Mat padded;
    cv::copyMakeBorder(input_image, padded, r, r, r, r, cv::BORDER_REFLECT);

    torch::Tensor img_t = torch::from_blob(
        padded.data, {padded.rows, padded.cols, 3}, torch::kF32
    ).permute({2, 0, 1}).clone();

    return img_t.unfold(1, window_size, 1)
                .unfold(2, window_size, 1)
                .permute({1, 2, 0, 3, 4})
                .reshape({input_image.rows * input_image.cols, 3, window_size, window_size})
                .contiguous();
}

int main( int argc, char** argv )
{
	help();
    
	char* filename = (char*)"images/flower.png";
    cv::Mat image = imread(filename, cv::IMREAD_COLOR);
    image.convertTo(image,CV_32FC3,1.0f/255.0f);

	cv::namedWindow( "Image",cv::WINDOW_KEEPRATIO);
	cv::imshow( "Image", image );

    filename = (char*)"images/flower_label.png";
    cv::Mat labels = imread(filename, cv::IMREAD_GRAYSCALE);
    labels.convertTo(labels,CV_32FC1,1.0f/255.0f);

    cv::namedWindow( "Labels",cv::WINDOW_KEEPRATIO);
	cv::imshow( "Labels", labels );

    cv::Mat* X = calculate_feature_vectors(image);
    cv::Mat weights = cv::Mat::zeros(1,ATTRIBUTE_VECTOR_SIZE,CV_32F);
    cv::Mat Y_pred = cv::Mat(image.size(),CV_32F);



    float learning_rate = 0.1;
    int num_epochs = 500; 

    torch::Tensor X_torch = calculate_feature_vectors_as_torch_tensors(image);
    FeedForwardModule model(ATTRIBUTE_VECTOR_SIZE, 16);
    torch::Tensor Y_torch = create_torch_labels_from_label_image(labels);

    // we ensure that both models start with the same initial values for the parameters in order to be able to more easily compare them. 
    // for(auto params : model->parameters()){
    //     for(int i = 0; i < ATTRIBUTE_VECTOR_SIZE;i++){
    //         weights.at<float>(0,i) = params[0][i].item().toFloat();
    //     }
    // }

    // //task 7
    // torch::optim::SGD optimizer(model->parameters(), learning_rate);

    // for(int i = 0; i < num_epochs; i++){

    //     calculate_linear_function_output(X,weights,Y_pred);
        
    //     float current_loss = calculate_objective_function(X,weights,Y_pred,labels);

    //     cv::Mat grad = compute_grad(X,weights,Y_pred,labels);

    //     weights -= grad * learning_rate;

    //     float gradient_magnitude = cv::norm(grad);

    //     if((i % 100) == 0){
    //         std::cout << std::endl;
    //         std::cout << "Epoch: " << i << std::endl;
    //         std::cout << "current loss: " << current_loss  << std::endl;
    //         if(NEIGHBORHOOD_RADIUS == 0){
    //             std::cout << grad << std::endl;
    //             std::cout << weights << std::endl;
    //         } 
    //     }

    //     if(gradient_magnitude < EPSILON){
    //         break;
    //     }

    //     //task 3
    //     torch::Tensor Y_pred_torch = model->forward(X_torch);
    //     //task 5
    //     torch::Tensor loss = torch::binary_cross_entropy(Y_pred_torch, Y_torch);
    //     //task 6
    //     loss.backward();
    //     //task 8
    //     optimizer.step();
    //     //task 9
    //     if ((i % 100) == 0){
    //         std::cout << "Torch loss: " << loss.item<float>() << std::endl;
    //         if (NEIGHBORHOOD_RADIUS == 0){
    //             std::cout << "Torch gradient: " << model->parameters()[0].grad() << std::endl;
    //             std::cout << "Torch weights: " << model->parameters()[0] << std::endl;
    //         }
    //     }
    //     optimizer.zero_grad();
    // }

    int window_size = 11;
    int kernel_size = 3;
    int batch_size = 128;
    int cnn_epochs = 400;

    torch::Tensor X_patches = create_patch_tensors(image, window_size);
    CNNSegModule cnn(window_size, kernel_size);
    torch::optim::SGD cnn_optimizer(cnn->parameters(), torch::optim::SGDOptions(0.1));

    int N = image.rows * image.cols;
    for (int epoch = 0; epoch < cnn_epochs; epoch++) {
        torch::Tensor perm = torch::randperm(N, torch::kLong);
        float total_loss = 0.0f;
        int num_batches = 0;

        for (int start = 0; start < N; start += batch_size) {
            int end = std::min(start + batch_size, N);
            torch::Tensor idx = perm.slice(0, start, end);
            torch::Tensor X_batch = X_patches.index_select(0, idx);
            torch::Tensor Y_batch = Y_torch.index_select(0, idx);

            torch::Tensor Y_pred_batch = cnn->forward(X_batch);
            torch::Tensor loss = torch::binary_cross_entropy(Y_pred_batch, Y_batch);
            loss.backward();
            cnn_optimizer.step();
            cnn_optimizer.zero_grad();

            total_loss += loss.item<float>();
            num_batches++;
        }
        std::cout << "CNN Epoch " << epoch << " avg loss: " << (total_loss / num_batches) << std::endl;
    }


    if(wait_for_and_process_key_input() == STATUS_QUIT_APPLICATION) return 0;

    delete [] X;

    return 0;

}