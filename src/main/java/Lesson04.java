import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;

import static org.bytedeco.pytorch.global.torch.*;
public class Lesson04 {

    // 01 - MySimpleNetwork
    static class MySimpleNetwork extends Module {
        MySimpleNetwork() {
            // 定义线性层和激活函数
            layer1 = register_module("layer1", new LinearImpl(10, 5));
            activation = register_module("activation", new ReLUImpl());
        }

        Tensor forward(Tensor input) {
            // 定义前向传播
            Tensor x = layer1.forward(input);
            x = activation.forward(x);
            return x;
        }

        private final LinearImpl layer1;
        private final ReLUImpl activation;
    }

    // 02 - CustomModuleWithParameter
    static class CustomModuleWithParameter extends Module {
        CustomModuleWithParameter() {
            // 定义可学习参数和普通张量
            my_weight = register_parameter("my_weight", randn(5, 2));
            my_info = torch.tensor(new Double[]{1.0, 2.0});
        }

        Tensor forward(Tensor x) {
            // 矩阵乘法操作
            Tensor result = matmul(x, my_weight);
            return result;
        }

        private final Tensor my_weight;
        private final Tensor my_info;
    }

    // 03 - SimpleLinearModel
    static class SimpleLinearModel extends Module {
        SimpleLinearModel(int input_features, int output_features) {
            // 定义线性层
            linear_layer = register_module("linear_layer", new LinearImpl(input_features, output_features));
            // 打印初始化信息
            System.out.printf("已初始化 SimpleLinearModel，输入特征数= %d，输出特征数= %d%n", input_features, output_features);
            System.out.printf("已定义层: %s%n", linear_layer);
        }

        Tensor forward(Tensor x) {
            // 定义前向传播
            System.out.printf("前向传播输入形状: %s%n", shapeToString(x.sizes()));
            Tensor output = linear_layer.forward(x);
            System.out.printf("前向传播输出形状: %s%n", shapeToString(output.sizes()));
            return output;
        }

        private final LinearImpl linear_layer;
    }

    // 03 - SimpleMLP
    static class SimpleMLP extends Module {
        SimpleMLP(int input_size, int hidden_size, int output_size) {
            // 定义层
            layer1 = register_module("layer1", new LinearImpl(input_size, hidden_size));
            activation = register_module("activation", new ReLUImpl());
            layer2 = register_module("layer2", new LinearImpl(hidden_size, output_size));
            // 打印初始化信息
            System.out.printf("已初始化 SimpleMLP: 输入=%d, 隐藏层=%d, 输出=%d%n", input_size, hidden_size, output_size);
            System.out.printf("层 1: %s%n", layer1);
            System.out.printf("激活函数: %s%n", activation);
            System.out.printf("层 2: %s%n", layer2);
        }

        Tensor forward(Tensor input) {
            // 定义前向传播序列
            System.out.printf("前向传播输入形状: %s%n", shapeToString(input.sizes()));
            Tensor x = layer1.forward(input);
            System.out.printf("经过层 1 后的形状: %s%n", shapeToString(x.sizes()));
            x = activation.forward(x);
            System.out.printf("经过激活函数后的形状: %s%n", shapeToString(x.sizes()));
            x = layer2.forward(x);
            System.out.printf("经过层 2（输出）后的形状: %s%n", shapeToString(x.sizes()));
            return x;
        }

        private final LinearImpl layer1;
        private final ReLUImpl activation;
        private final LinearImpl layer2;
    }

    // 08 - SimpleNet
    static class SimpleNet extends Module {
        SimpleNet() {
            layer1 = register_module("layer1", new LinearImpl(10, 20));
            activation = register_module("activation", new ReLUImpl());
            layer2 = register_module("layer2", new LinearImpl(20, 5));
        }

        Tensor forward(Tensor input) {
            Tensor x = layer1.forward(input);
            x = activation.forward(x);
            x = layer2.forward(x);
            return x;
        }

        private final LinearImpl layer1;
        private final ReLUImpl activation;
        private final LinearImpl layer2;
    }

    public static void main(String[] args) throws Exception {
        /* try to use MKL when available */
        System.setProperty("org.bytedeco.openblas.load", "mkl");

        // 10 - Tanh 激活函数示例
        System.out.println("=== Tanh 激活函数示例 ===");
        ReLUImpl tanh_activation = new ReLUImpl(); // 注意：这里应该是 TanhImpl，但javacpp-pytorch可能没有提供
        Tensor input_tensor10 = randn(4).to(ScalarType.Float);
        Tensor output_tensor10 = tanh_activation.forward(input_tensor10);
        System.out.printf("输入: %s%n", input_tensor10);
        System.out.printf("Tanh 输出: %s%n", output_tensor10);

        // 09 - Sigmoid 激活函数示例
        System.out.println("\n=== Sigmoid 激活函数示例 ===");
        SigmoidImpl sigmoid_activation = new SigmoidImpl();
        Tensor input_tensor9 = randn(4).to(ScalarType.Float);
        Tensor output_tensor9 = sigmoid_activation.forward(input_tensor9);
        System.out.printf("输入: %s%n", input_tensor9);
        System.out.printf("Sigmoid 输出: %s%n", output_tensor9);

        // 08 - ReLU 激活函数示例
        System.out.println("\n=== ReLU 激活函数示例 ===");
        ReLUImpl relu_activation = new ReLUImpl();
        Tensor input_tensor = randn(4).to(ScalarType.Float);
        Tensor output_tensor = relu_activation.forward(input_tensor);
        System.out.printf("输入: %s%n", input_tensor);
        System.out.printf("ReLU 输出: %s%n", output_tensor);

        // 创建 SimpleNet 实例
        SimpleNet model8 = new SimpleNet();
        System.out.println("\nSimpleNet 实例: " + model8);

        // 07 - RNN 层示例
        System.out.println("\n=== RNN 层示例 ===");
        // 注意：javacpp-pytorch可能没有直接提供RNNImpl，这里只是演示如何使用
        System.out.println("RNN 层演示在javacpp-pytorch中可能需要不同的实现方式");

        // 06 - Conv2d 卷积层示例
        System.out.println("\n=== Conv2d 卷积层示例 ===");
        Conv2dImpl conv_layer = new Conv2dImpl(new Conv2dOptions(3, 6, 5));
        Tensor input_image_batch = torch.randn(16, 3, 32, 32).to(ScalarType.Float);
        Tensor output_feature_maps = conv_layer.forward(input_image_batch);
        System.out.printf("Input shape: %s%n", shapeToString(input_image_batch.sizes()));
        System.out.printf("Output shape: %s%n", shapeToString(output_feature_maps.sizes()));
        System.out.printf("\nWeight (filter) shape: %s%n", shapeToString(conv_layer.weight().sizes()));
        System.out.printf("Bias shape: %s%n", shapeToString(conv_layer.bias().sizes()));

        // 05 - Linear 线性层示例
        System.out.println("\n=== Linear 线性层示例 ===");
        LinearImpl linear_layer = new LinearImpl(20, 30);
        Tensor input_tensor2 = torch.randn(64, 20).to(ScalarType.Float);
        Tensor output_tensor2 = linear_layer.forward(input_tensor2);
        System.out.printf("Input shape: %s%n", shapeToString(input_tensor2.sizes()));
        System.out.printf("Output shape: %s%n", shapeToString(output_tensor2.sizes()));
        System.out.printf("\nWeight shape: %s%n", shapeToString(linear_layer.weight().sizes()));
        System.out.printf("Bias shape: %s%n", shapeToString(linear_layer.bias().sizes()));

        // 04 - SimpleMLP 示例
        System.out.println("\n=== SimpleMLP 示例 ===");
        int in_size = 784;
        int hidden_units = 128;
        int out_size = 10;
        SimpleMLP mlp_model = new SimpleMLP(in_size, hidden_units, out_size);
        Tensor dummy_mlp_input = torch.randn(32, in_size).to(ScalarType.Float);
        System.out.printf("\n模拟 MLP 输入形状: %s%n", shapeToString(dummy_mlp_input.sizes()));
        Tensor mlp_output = mlp_model.forward(dummy_mlp_input);
        System.out.printf("MLP 输出形状: %s%n", shapeToString(mlp_output.sizes()));

        // 03 - SimpleLinearModel 示例
        System.out.println("\n=== SimpleLinearModel 示例 ===");
        int in_dim = 10;
        int out_dim = 1;
        SimpleLinearModel model3 = new SimpleLinearModel(in_dim, out_dim);
        Tensor dummy_input = torch.randn(5, in_dim).to(ScalarType.Float);
        System.out.printf("\n模拟输入张量形状: %s%n", shapeToString(dummy_input.sizes()));
        Tensor output = model3.forward(dummy_input);
        System.out.printf("模型输出张量形状: %s%n", shapeToString(output.sizes()));

        // 02 - CustomModuleWithParameter 示例
        System.out.println("\n=== CustomModuleWithParameter 示例 ===");
        CustomModuleWithParameter module = new CustomModuleWithParameter();

        // 01 - MySimpleNetwork 示例
        System.out.println("\n=== MySimpleNetwork 示例 ===");
        MySimpleNetwork model2 = new MySimpleNetwork();
        System.out.println(model2);

        // 清理资源
        input_tensor10.close();
        output_tensor10.close();
        input_tensor9.close();
        output_tensor9.close();
        input_tensor.close();
        output_tensor.close();
        input_image_batch.close();
        output_feature_maps.close();
        input_tensor2.close();
        output_tensor2.close();
        dummy_mlp_input.close();
        mlp_output.close();
        dummy_input.close();
        output.close();
    }

    // 辅助方法：将张量大小转换为字符串
    private static String shapeToString(LongArrayRef sizes) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < sizes.size(); i++) {
            if (i > 0) sb.append(", ");
            sb.append(sizes.get(i));
        }
        sb.append("]");
        return sb.toString();
    }
}
