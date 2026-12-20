// TU Dresden, Inf, CV1 Ex5, Jannik Presberger
//-----------------------------------------------------------------------------
// Solution of the programming tasks of exercise 5, in two parts:
//   part 1 (tasks 3-9):   logistic regression with a linear function on the colors of single pixels,
//                         implemented by hand as in exercise 4 and with LibTorch, trained side by side;
//   part 2 (tasks 10-11): a feedforward neural network or a convolutional neural network on the
//                         window around every pixel, for the same task (flower vs. background).
// Usage: CV_Ex5_Solution [ffn|cnn]   (model of part 2, default: cnn)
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
#include <string>
#include <filesystem>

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

#define USE_REGULARIZER false

// part 2: train the network (true) or load the parameters saved by an earlier run (false; if no parameter file exists, the network is trained)
#define LEARN_MODEL_PARAMETERS true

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
	std::cout << "\nTU Dresden, Inf, CV1 Ex5, Jannik Presberger" << std::endl;
    std::cout << "Press Space to continue" << std::endl;
    std::cout << "Press Esc to quit the application" << std::endl;
}

//-----------------------------------------------------------------------------
// part 1: logistic regression as in exercise 4
//-----------------------------------------------------------------------------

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

    if(USE_REGULARIZER){
        total_loss += 1.0/(2 * SIGMA *SIGMA) * weights.dot(weights);
    }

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

        if(USE_REGULARIZER){
            grad.at<float>(0,i) += 1.0 / (SIGMA * SIGMA) * weights.at<float>(0,i);
        }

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

void classify_image(cv::Mat& image,const cv::Mat& learned_weights){

    cv::Mat* X = calculate_feature_vectors(image);

    cv::Mat Y_pred = cv::Mat(image.size(),CV_32F);

    calculate_linear_function_output(X,learned_weights,Y_pred);

    cv::Mat classified_pixels = cv::Mat::zeros(image.size(),CV_32FC3);

    for(int row = 0; row < image.rows;row++){
        for(int col = 0; col < image.cols;col++){

            if(Y_pred.at<float>(row,col) >= 0.0){
                classified_pixels.at<cv::Vec3f>(row,col) = image.at<cv::Vec3f>(row,col);
            }
        }
    }

    cv::namedWindow("Classification",cv::WINDOW_KEEPRATIO);
    cv::imshow("Classification",classified_pixels);

    delete [] X;

}

// task 3: logistic regression model p(y = 1 | x) = sigmoid(<x, theta>); the constant attribute 1 of x replaces the bias
struct LinearModuleImpl : torch::nn::Module{
    LinearModuleImpl(int feature_vector_size) : linear(torch::nn::Linear(torch::nn::LinearOptions(feature_vector_size,1).bias(false))), sigmoid(torch::nn::Sigmoid()){
        register_module("linear",linear);
        register_module("sigmoid",sigmoid);
    }

    torch::Tensor forward(const torch::Tensor& X){
        torch::Tensor Y_logits = linear(X);
        return sigmoid(Y_logits);
    }

    torch::nn::Linear linear;
    torch::nn::Sigmoid sigmoid;
};
TORCH_MODULE(LinearModule);

Status_Code run_logistic_regression(){

    std::cout << "\n---- part 1 (tasks 3-9): logistic regression, by hand and with LibTorch" << std::endl;

	char* filename = (char*)"../images/flower.png";
    cv::Mat image = imread(filename, cv::IMREAD_COLOR);
    image.convertTo(image,CV_32FC3,1.0f/255.0f);

	cv::namedWindow( "Image",cv::WINDOW_KEEPRATIO);
	cv::imshow( "Image", image );

    filename = (char*)"../images/flower_label.png";
    cv::Mat labels = imread(filename, cv::IMREAD_GRAYSCALE);
    labels.convertTo(labels,CV_32FC1,1.0f/255.0f);

    cv::namedWindow( "Labels",cv::WINDOW_KEEPRATIO);
	cv::imshow( "Labels", labels );

    cv::Mat* X = calculate_feature_vectors(image);
    cv::Mat weights = cv::Mat::zeros(1,ATTRIBUTE_VECTOR_SIZE,CV_32F);
    cv::Mat Y_pred = cv::Mat(image.size(),CV_32F);

    // The yellow center of the flower makes up only about 4 % of the flower pixels and differs from the green
    // background mainly in its red value. Gradient descent needs a few thousand steps until the weights
    // separate it from the background; with too few steps (or a smaller learning rate), the center is
    // classified as background.
    float learning_rate = 1.0;
    int num_epochs = 10000;

    torch::Tensor X_torch = calculate_feature_vectors_as_torch_tensors(image);
    LinearModule model(ATTRIBUTE_VECTOR_SIZE);
    torch::Tensor Y_torch = create_torch_labels_from_label_image(labels);

    // we ensure that both models start with the same initial values for the parameters in order to be able to more easily compare them.
    for(auto params : model->parameters()){
        for(int i = 0; i < ATTRIBUTE_VECTOR_SIZE;i++){
            weights.at<float>(0,i) = params[0][i].item().toFloat();
        }
    }

    // task 7
    torch::optim::SGD optimizer = torch::optim::SGD(model->parameters(), torch::optim::SGDOptions(learning_rate));

    for(int i = 0; i < num_epochs; i++){

        // implementation of exercise 4
        calculate_linear_function_output(X,weights,Y_pred);

        float current_loss = calculate_objective_function(X,weights,Y_pred,labels);

        cv::Mat grad = compute_grad(X,weights,Y_pred,labels);

        weights -= grad * learning_rate;

        float gradient_magnitude = cv::norm(grad);

        // LibTorch: model (task 3), loss (task 5), gradient (task 6) and optimizer step (tasks 7 and 8)
        optimizer.zero_grad();

        torch::Tensor Y_pred_torch = model->forward(X_torch).squeeze(1);

        torch::Tensor loss = torch::binary_cross_entropy(Y_pred_torch,Y_torch);

        if(USE_REGULARIZER){
            for(auto params : model->parameters()){
                loss += (1.0 /(2.0f * SIGMA * SIGMA)) * params[0].dot(params[0]);
            }
        }

        loss.backward();

        // task 9: compare the two implementations
        if((i % 500) == 0 || gradient_magnitude < EPSILON){
            std::cout << std::endl;
            std::cout << "Epoch: " << i << std::endl;
            std::cout << "loss, by hand:   " << current_loss << std::endl;
            std::cout << "loss, LibTorch:  " << loss.item<float>() << std::endl;
            if(NEIGHBORHOOD_RADIUS == 0){
                std::cout << "gradient, by hand:  " << grad << std::endl;
                std::cout << "gradient, LibTorch: " << model->linear->weight.grad() << std::endl;
            }
        }

        optimizer.step();

        if(gradient_magnitude < EPSILON){
            std::cout << "converged after " << i + 1 << " epochs" << std::endl;
            break;
        }
    }

    std::cout << "\nweights, by hand:  " << weights << std::endl;
    std::cout << "weights, LibTorch: " << model->linear->weight << std::endl;

    filename = (char*)"../images/flower_test.png";
    cv::Mat test_image = imread(filename, cv::IMREAD_COLOR);
    test_image.convertTo(test_image,CV_32FC3,1.0f/255.0f);

    classify_image(test_image,weights);

    calculate_linear_function_output(X,weights,Y_pred);
    cv::normalize(Y_pred,Y_pred,0,1,cv::NORM_MINMAX);

    cv::namedWindow("Output",cv::WINDOW_KEEPRATIO);
    cv::imshow("Output",Y_pred);

    delete [] X;

    return wait_for_and_process_key_input();

}

//-----------------------------------------------------------------------------
// part 2: neural networks on the window around every pixel
//-----------------------------------------------------------------------------

// task 10: feedforward network with two fully connected layers
struct FeedForwardModuleImpl : torch::nn::Module{
    FeedForwardModuleImpl(int input_size,int hidden_size) :
        fully_connected_1(torch::nn::Linear(torch::nn::LinearOptions(input_size,hidden_size))),
        fully_connected_2(torch::nn::Linear(torch::nn::LinearOptions(hidden_size,1)))
    {
        register_module("fully_connected_1",fully_connected_1);
        register_module("fully_connected_2",fully_connected_2);
    }

    torch::Tensor forward(const torch::Tensor& X){
        torch::Tensor out = X.flatten(1);
        out = fully_connected_1(out);
        out = torch::relu(out);
        out = fully_connected_2(out);
        return torch::sigmoid(out);
    }

    torch::nn::Linear fully_connected_1;
    torch::nn::Linear fully_connected_2;
};
TORCH_MODULE(FeedForwardModule);

// convolution, tanh and max-pooling; the padding of the convolution keeps the size s, and the max-pooling
// (kernel 2, stride 2, padding 1) gives floor((s + 2 - 2) / 2) + 1 = floor(s/2) + 1, e.g. 21 -> 11, 10 -> 6, 2 -> 2
struct Conv2DMaxPoolModuleImpl : torch::nn::Module{
    Conv2DMaxPoolModuleImpl(int num_input_channels, int num_output_channels, int kernel_size) :
        conv_layer(torch::nn::Conv2d(torch::nn::Conv2dOptions(num_input_channels,num_output_channels,kernel_size).padding(kernel_size/2))),
        max_pool(torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).padding(1)))
    {
        register_module("conv_layer",conv_layer);
        register_module("max_pool",max_pool);
    }

    torch::Tensor forward(const torch::Tensor& X){

        torch::Tensor out = conv_layer(X);
        out = torch::tanh(out);
        out = max_pool(out);

        return out;
    }

    torch::nn::Conv2d conv_layer;
    torch::nn::MaxPool2d max_pool;
};
TORCH_MODULE(Conv2DMaxPoolModule);

// task 11: CNN in the style of Ciresan et al. (two convolution and max-pooling layers and a fully connected layer)
struct CNNSegModuleImpl : torch::nn::Module{
    CNNSegModuleImpl(int window_size, int kernel_size) :
        conv_2d_layer_1(Conv2DMaxPoolModule(3,32,kernel_size)),
        conv_2d_layer_2(Conv2DMaxPoolModule(32,64,kernel_size)),
        fully_connected_1(torch::nn::Linear(torch::nn::LinearOptions(64 * size_after_pooling(window_size) * size_after_pooling(window_size),1)))
    {
        register_module("conv_2d_layer_1",conv_2d_layer_1);
        register_module("conv_2d_layer_2",conv_2d_layer_2);
        register_module("fully_connected_1",fully_connected_1);
    }

    static int size_after_pooling(int window_size){
        // two layers of Conv2DMaxPoolModule, each maps the size s to floor(s/2) + 1
        int size = window_size;
        for(int layer = 0; layer < 2; layer++){
            size = size / 2 + 1;
        }
        return size;
    }

    torch::Tensor forward(const torch::Tensor& X){

        torch::Tensor out = conv_2d_layer_1(X);
        out = conv_2d_layer_2(out);
        out = out.flatten(1);
        out = fully_connected_1(out);

        return torch::sigmoid(out);
    }

    Conv2DMaxPoolModule conv_2d_layer_1;
    Conv2DMaxPoolModule conv_2d_layer_2;
    torch::nn::Linear fully_connected_1;
};
TORCH_MODULE(CNNSegModule);

// pixels of an image with their labels; sample i is the window of size (2 border_size + 1)^2 around pixel i
// (the image is extended by reflection at its border) and the label of pixel i
class FlowerDataset : public torch::data::Dataset<FlowerDataset>{

public:
    FlowerDataset(const std::string& samples_path, const std::string& labels_path, int border_size){
        image_border_size = border_size;

        cv::Mat image = cv::imread(samples_path, cv::IMREAD_COLOR);
        image.convertTo(image,CV_32FC3,1.0f/255.0f);

        this->img_num_cols = image.cols;
        this->total_num_pixels = image.cols * image.rows;

        cv::copyMakeBorder(image,this->image_with_border,this->image_border_size,this->image_border_size,this->image_border_size,this->image_border_size,cv::BORDER_REFLECT);

        cv::Mat labels = imread(labels_path, cv::IMREAD_GRAYSCALE);
        labels.convertTo(this->label_img,CV_32FC1,1.0f/255.0f);

    }

    torch::data::Example<> get(size_t index) override{

        int row_index = index / this->img_num_cols;
        int col_index = index % this->img_num_cols;

        cv::Mat window;
        this->image_with_border(cv::Range(row_index,row_index + 2 * image_border_size + 1),cv::Range(col_index, col_index + 2 * image_border_size + 1)).copyTo(window);

        float label = this->label_img.at<float>(row_index,col_index);

        // from_blob does not copy the data of the local window, hence the clone
        torch::Tensor feature_vector_tensor = torch::from_blob(window.data,{window.rows,window.cols,3}, torch::kF32).permute({2,0,1});
        torch::Tensor label_tensor = torch::full({1},label);

        return {feature_vector_tensor.clone(),label_tensor};
    };

    torch::optional<size_t> size() const override{
        return this->total_num_pixels;
    };

private:
    int image_border_size;
    int total_num_pixels;
    int img_num_cols;

    cv::Mat image_with_border;
    cv::Mat label_img;

};

template<typename Model>
void run_neural_network(Model model, int window_radius, float learning_rate, int num_epochs, torch::Device device){

    std::string parameter_file_name = model->name() + "_parameters.pt";
    model->to(device);

    bool learn_parameters = LEARN_MODEL_PARAMETERS;
    if(!learn_parameters && !std::filesystem::exists(parameter_file_name)){
        std::cout << "No parameter file '" << parameter_file_name << "' found, training the model." << std::endl;
        learn_parameters = true;
    }

    if(learn_parameters){
        auto flower_dataset = FlowerDataset("../images/flower.png","../images/flower_label.png",window_radius).map(torch::data::transforms::Stack<>());
        auto flower_dataset_sampler = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(std::move(flower_dataset),500);

        torch::optim::SGD optimizer = torch::optim::SGD(model->parameters(), torch::optim::SGDOptions(learning_rate).weight_decay(0.001));

        for(int i = 1; i <= num_epochs; i++){

            float running_loss = 0.0;
            int num_batches = 0;

            for(auto &batch: *flower_dataset_sampler){

                optimizer.zero_grad();

                torch::Tensor Y_pred_torch = model->forward(batch.data.to(device));
                torch::Tensor loss = torch::binary_cross_entropy(Y_pred_torch,batch.target.to(device));

                loss.backward();
                optimizer.step();

                running_loss += loss.item<float>();
                num_batches++;
            }

            if(i == 1 || i % 25 == 0){
                std::cout << "Epoch: " << i << " loss: " << running_loss / num_batches << std::endl;
            }
        }

        torch::save(model,parameter_file_name);
    }else{
        torch::load(model,parameter_file_name,device);
    }

    // classify every pixel of the test image
    cv::Mat test_image = cv::imread("../images/flower_test.png",cv::IMREAD_COLOR);
    test_image.convertTo(test_image,CV_32FC3,1.0f/255.0f);

    auto flower_test_dataset = FlowerDataset("../images/flower_test.png","../images/flower_test_labels.png",window_radius).map(torch::data::transforms::Stack<>());
    auto flower_test_dataset_sampler = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(std::move(flower_test_dataset),1024);

    cv::Mat probabilities = cv::Mat::zeros(test_image.size(),CV_32F);
    cv::Mat classified_pixels = cv::Mat::zeros(test_image.size(),CV_32FC3);

    int true_positive = 0;
    int true_negative = 0;
    int false_positive = 0;
    int false_negative = 0;

    torch::NoGradGuard no_grad; // inference only: don't keep activations for backprop
    model->eval();

    int index = 0;
    for(auto &batch: *flower_test_dataset_sampler){

        // copy the predictions back to the CPU once; calling .item() on a GPU tensor per pixel is very slow
        torch::Tensor output = model->forward(batch.data.to(device)).to(torch::kCPU).flatten();
        torch::Tensor target = batch.target.flatten();
        auto prob = output.accessor<float,1>();
        auto label = target.accessor<float,1>();

        for(int i = 0; i < output.size(0); i++, index++){

            int row = index / test_image.cols;
            int col = index % test_image.cols;

            probabilities.at<float>(row,col) = prob[i];

            bool predicted_flower = prob[i] >= 0.5;
            bool is_flower = label[i] >= 0.5;

            if(predicted_flower){
                classified_pixels.at<cv::Vec3f>(row,col) = test_image.at<cv::Vec3f>(row,col);
            }

            if(predicted_flower && is_flower) true_positive++;
            if(predicted_flower && !is_flower) false_positive++;
            if(!predicted_flower && is_flower) false_negative++;
            if(!predicted_flower && !is_flower) true_negative++;
        }
    }

    float accuracy = (float)(true_positive + true_negative)/(float)(true_positive + true_negative + false_positive + false_negative);

    std::cout << "test accuracy: " << accuracy << " (true positives " << true_positive << ", false positives " << false_positive
              << ", false negatives " << false_negative << ", true negatives " << true_negative << ")" << std::endl;

    cv::namedWindow("Network probability",cv::WINDOW_KEEPRATIO);
    cv::imshow("Network probability",probabilities);
    cv::namedWindow("Network classification",cv::WINDOW_KEEPRATIO);
    cv::imshow("Network classification",classified_pixels);
}

int main( int argc, char** argv )
{
	help();

    std::string network = argc > 1 ? argv[1] : "ffn";
    if(network != "ffn" && network != "cnn"){
        std::cout << "usage: " << argv[0] << " [ffn|cnn]" << std::endl;
        return 1;
    }

    if(run_logistic_regression() == STATUS_QUIT_APPLICATION) return 0;

    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available()) {
        std::cout << "CUDA is available! Training on GPU." << std::endl;
        device = torch::kCUDA;
    }

    int window_radius = 10;
    int window_size = 2 * window_radius + 1;

    // on a CPU, the training of the CNN takes several minutes per 50 epochs; 50 epochs already give almost the
    // same accuracy as 250
    int num_epochs = device.is_cuda() ? 250 : 50;

    if(network == "ffn"){
        std::cout << "\n---- part 2 (task 10): feedforward network on " << window_size << " x " << window_size << " windows" << std::endl;
        run_neural_network(FeedForwardModule(window_size * window_size * 3,300), window_radius, 0.1, num_epochs, device);
    }else{
        std::cout << "\n---- part 2 (task 11): CNN on " << window_size << " x " << window_size << " windows" << std::endl;
        run_neural_network(CNNSegModule(window_size,5), window_radius, 0.1, num_epochs, device);
    }

    if(wait_for_and_process_key_input() == STATUS_QUIT_APPLICATION) return 0;

    return 0;

}
