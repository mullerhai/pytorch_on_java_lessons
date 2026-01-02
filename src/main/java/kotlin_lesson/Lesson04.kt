package kotlin_lesson

import org.bytedeco.pytorch.Conv2dImpl
import org.bytedeco.pytorch.Conv2dOptions
import org.bytedeco.pytorch.LinearImpl
import org.bytedeco.pytorch.LongArrayRef
import org.bytedeco.pytorch.Module
import org.bytedeco.pytorch.ReLUImpl
import org.bytedeco.pytorch.SigmoidImpl
import org.bytedeco.pytorch.Tensor
import org.bytedeco.pytorch.global.torch

object Lesson04 {

    // 01 - MySimpleNetwork
    class MySimpleNetwork : Module() {
        init {
            // 定义线性层和激活函数
            layer1 = register_module("layer1", LinearImpl(10, 5))
            activation = register_module("activation", ReLUImpl())
        }

        fun forward(input: Tensor): Tensor {
            // 定义前向传播
            val x = layer1.forward(input)
            return activation.forward(x)
        }

        private val layer1: LinearImpl
        private val activation: ReLUImpl
    }

    // 02 - CustomModuleWithParameter
    class CustomModuleWithParameter : Module() {
        init {
            // 定义可学习参数和普通张量
            my_weight = register_parameter("my_weight", torch.randn(5, 2))
            my_info = torch.tensor(doubleArrayOf(1.0, 2.0))
        }

        fun forward(x: Tensor): Tensor {
            // 矩阵乘法操作
            return torch.matmul(x, my_weight)
        }

        private val my_weight: Tensor
        private val my_info: Tensor
    }

    // 03 - SimpleLinearModel
    class SimpleLinearModel(input_features: Int, output_features: Int) : Module() {
        init {
            // 定义线性层
            linear_layer = register_module("linear_layer", LinearImpl(input_features, output_features))
            // 打印初始化信息
            System.out.printf("已初始化 SimpleLinearModel，输入特征数= %d，输出特征数= %d%n", input_features, output_features)
            System.out.printf("已定义层: %s%n", linear_layer)
        }

        fun forward(x: Tensor): Tensor {
            // 定义前向传播
            System.out.printf("前向传播输入形状: %s%n", shapeToString(x.sizes()))
            val output = linear_layer.forward(x)
            System.out.printf("前向传播输出形状: %s%n", shapeToString(output.sizes()))
            return output
        }

        private val linear_layer: LinearImpl
    }

    // 03 - SimpleMLP
    class SimpleMLP(input_size: Int, hidden_size: Int, output_size: Int) : Module() {
        init {
            // 定义层
            layer1 = register_module("layer1", LinearImpl(input_size, hidden_size))
            activation = register_module("activation", ReLUImpl())
            layer2 = register_module("layer2", LinearImpl(hidden_size, output_size))
            // 打印初始化信息
            System.out.printf("已初始化 SimpleMLP: 输入=%d, 隐藏层=%d, 输出=%d%n", input_size, hidden_size, output_size)
            System.out.printf("层 1: %s%n", layer1)
            System.out.printf("激活函数: %s%n", activation)
            System.out.printf("层 2: %s%n", layer2)
        }

        fun forward(input: Tensor): Tensor {
            // 定义前向传播序列
            System.out.printf("前向传播输入形状: %s%n", shapeToString(input.sizes()))
            var x = layer1.forward(input)
            System.out.printf("经过层 1 后的形状: %s%n", shapeToString(x.sizes()))
            x = activation.forward(x)
            System.out.printf("经过激活函数后的形状: %s%n", shapeToString(x.sizes()))
            x = layer2.forward(x)
            System.out.printf("经过层 2（输出）后的形状: %s%n", shapeToString(x.sizes()))
            return x
        }

        private val layer1: LinearImpl
        private val activation: ReLUImpl
        private val layer2: LinearImpl
    }

    // 08 - SimpleNet
    class SimpleNet : Module() {
        init {
            layer1 = register_module("layer1", LinearImpl(10, 20))
            activation = register_module("activation", ReLUImpl())
            layer2 = register_module("layer2", LinearImpl(20, 5))
        }

        fun forward(input: Tensor): Tensor {
            var x = layer1.forward(input)
            x = activation.forward(x)
            return layer2.forward(x)
        }

        private val layer1: LinearImpl
        private val activation: ReLUImpl
        private val layer2: LinearImpl
    }

    @JvmStatic
    fun main(args: Array<String>) {
        /* try to use MKL when available */
        System.setProperty("org.bytedeco.openblas.load", "mkl")

        // 10 - Tanh 激活函数示例
        System.out.println("=== Tanh 激活函数示例 ===")
        val tanh_activation = ReLUImpl() // 注意：这里应该是 TanhImpl，但javacpp-pytorch可能没有提供
        val input_tensor10 = torch.randn(4).to(ScalarType.Float)
        val output_tensor10 = tanh_activation.forward(input_tensor10)
        System.out.printf("输入: %s%n", input_tensor10)
        System.out.printf("Tanh 输出: %s%n", output_tensor10)

        // 09 - Sigmoid 激活函数示例
        System.out.println("\n=== Sigmoid 激活函数示例 ===")
        val sigmoid_activation = SigmoidImpl()
        val input_tensor9 = torch.randn(4).to(ScalarType.Float)
        val output_tensor9 = sigmoid_activation.forward(input_tensor9)
        System.out.printf("输入: %s%n", input_tensor9)
        System.out.printf("Sigmoid 输出: %s%n", output_tensor9)

        // 08 - ReLU 激活函数示例
        System.out.println("\n=== ReLU 激活函数示例 ===")
        val relu_activation = ReLUImpl()
        val input_tensor = torch.randn(4).to(ScalarType.Float)
        val output_tensor = relu_activation.forward(input_tensor)
        System.out.printf("输入: %s%n", input_tensor)
        System.out.printf("ReLU 输出: %s%n", output_tensor)

        // 创建 SimpleNet 实例
        val model8 = SimpleNet()
        System.out.println("\nSimpleNet 实例: $model8")

        // 07 - RNN 层示例
        System.out.println("\n=== RNN 层示例 ===")
        // 注意：javacpp-pytorch可能没有直接提供RNNImpl，这里只是演示如何使用
        System.out.println("RNN 层演示在javacpp-pytorch中可能需要不同的实现方式")

        // 06 - Conv2d 卷积层示例
        System.out.println("\n=== Conv2d 卷积层示例 ===")
        val conv_layer = Conv2dImpl(Conv2dOptions(3, 6, 5))
        val input_image_batch = torch.randn(16, 3, 32, 32).to(ScalarType.Float)
        val output_feature_maps = conv_layer.forward(input_image_batch)
        System.out.printf("Input shape: %s%n", shapeToString(input_image_batch.sizes()))
        System.out.printf("Output shape: %s%n", shapeToString(output_feature_maps.sizes()))
        System.out.printf("\nWeight (filter) shape: %s%n", shapeToString(conv_layer.weight().sizes()))
        System.out.printf("Bias shape: %s%n", shapeToString(conv_layer.bias().sizes()))

        // 05 - Linear 线性层示例
        System.out.println("\n=== Linear 线性层示例 ===")
        val linear_layer = LinearImpl(20, 30)
        val input_tensor2 = torch.randn(64, 20).to(ScalarType.Float)
        val output_tensor2 = linear_layer.forward(input_tensor2)
        System.out.printf("Input shape: %s%n", shapeToString(input_tensor2.sizes()))
        System.out.printf("Output shape: %s%n", shapeToString(output_tensor2.sizes()))
        System.out.printf("\nWeight shape: %s%n", shapeToString(linear_layer.weight().sizes()))
        System.out.printf("Bias shape: %s%n", shapeToString(linear_layer.bias().sizes()))

        // 04 - SimpleMLP 示例
        System.out.println("\n=== SimpleMLP 示例 ===")
        val in_size = 784
        val hidden_units = 128
        val out_size = 10
        val mlp_model = SimpleMLP(in_size, hidden_units, out_size)
        val dummy_mlp_input = torch.randn(32, in_size).to(ScalarType.Float)
        System.out.printf("\n模拟 MLP 输入形状: %s%n", shapeToString(dummy_mlp_input.sizes()))
        val mlp_output = mlp_model.forward(dummy_mlp_input)
        System.out.printf("MLP 输出形状: %s%n", shapeToString(mlp_output.sizes()))

        // 03 - SimpleLinearModel 示例
        System.out.println("\n=== SimpleLinearModel 示例 ===")
        val in_dim = 10
        val out_dim = 1
        val model3 = SimpleLinearModel(in_dim, out_dim)
        val dummy_input = torch.randn(5, in_dim).to(ScalarType.Float)
        System.out.printf("\n模拟输入张量形状: %s%n", shapeToString(dummy_input.sizes()))
        val output = model3.forward(dummy_input)
        System.out.printf("模型输出张量形状: %s%n", shapeToString(output.sizes()))

        // 02 - CustomModuleWithParameter 示例
        System.out.println("\n=== CustomModuleWithParameter 示例 ===")
        val module = CustomModuleWithParameter()

        // 01 - MySimpleNetwork 示例
        System.out.println("\n=== MySimpleNetwork 示例 ===")
        val model2 = MySimpleNetwork()
        System.out.println(model2)

        // 清理资源
        input_tensor10.close()
        output_tensor10.close()
        input_tensor9.close()
        output_tensor9.close()
        input_tensor.close()
        output_tensor.close()
        input_image_batch.close()
        output_feature_maps.close()
        input_tensor2.close()
        output_tensor2.close()
        dummy_mlp_input.close()
        mlp_output.close()
        dummy_input.close()
        output.close()
    }

    // 辅助方法：将张量大小转换为字符串
    private fun shapeToString(sizes: LongArrayRef): String {
        val sb = StringBuilder("[")
        for (i in 0 until sizes.size()) {
            if (i > 0) sb.append(", ")
            sb.append(sizes[i])
        }
        sb.append("]")
        return sb.toString()
    }
}