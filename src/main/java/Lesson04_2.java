import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;

import static org.bytedeco.pytorch.global.torch.*;

public class Lesson04_2 {

    // SimpleNets 网络定义
    static class SimpleNets extends Module {
        SimpleNets(int input_size, int hidden_size, int output_size) {
            // 定义网络层
            layer_1 = register_module("layer_1", new LinearImpl(input_size, hidden_size));
            relu = register_module("relu", new ReLUImpl());
            layer_2 = register_module("layer_2", new LinearImpl(hidden_size, output_size));
        }

        Tensor forward(Tensor input) {
            // 定义前向传播
            Tensor x = layer_1.forward(input);
            x = relu.forward(x);
            x = layer_2.forward(x);
            // 注意：如果后续使用BCEWithLogitsLoss，这里不应用Sigmoid
            return x;
        }

        private final LinearImpl layer_1;
        private final ReLUImpl relu;
        private final LinearImpl layer_2;
    }

    public static void main(String[] args) throws Exception {
        /* try to use MKL when available */
        System.setProperty("org.bytedeco.openblas.load", "mkl");

        // 08 - 定义网络参数和实例化网络
        System.out.println("=== 08 - 网络定义和实例化 ===");
        int input_features = 2;
        int hidden_units = 10;
        int output_classes = 1; // 二分类logit的单个输出

        // 实例化网络
        SimpleNets model_08 = new SimpleNets(input_features, hidden_units, output_classes);

        // 打印模型结构
        System.out.println("模型结构: " + model_08);

        // 09 - 数据准备、损失和优化器
        System.out.println("\n=== 09 - 数据准备、损失和优化器 ===");
        // 创建虚拟输入数据和标签
        Tensor dummy_input = torch.randn(5, input_features).to(ScalarType.Float);
        Tensor dummy_labels = torch.randint(0, 2, new LongArrayRef(new LongPointer(5, 1))).to(ScalarType.Float);

        // 损失函数：带Logits的二元交叉熵
        BCEWithLogitsLossImpl criterion = new BCEWithLogitsLossImpl();

        // 优化器：Adam
        double learning_rate = 0.01;
        Adam optimizer_09 = new Adam(model_08.parameters(), new AdamOptions(learning_rate));

        System.out.println("使用的损失函数: " + criterion);
        System.out.println("使用的优化器: " + optimizer_09);

        // 10 - 模拟单个训练步骤
        System.out.println("\n=== 10 - 模拟单个训练步骤 ===");
        // 1. 前向传播
        Tensor outputs = model_08.forward(dummy_input);
        System.out.println("模型输出（logits）形状：" + shapeToString(outputs.sizes()));

        // 2. 计算损失
        Tensor loss = criterion.forward(outputs, dummy_labels);
        System.out.println("计算的损失：" + loss.item_float());

        // 3. 反向传播
        optimizer_09.zero_grad();
        loss.backward();

        // 4. 优化器步骤
        optimizer_09.step();

        // 07 - 训练循环示例
        System.out.println("\n=== 07 - 训练循环示例 ===");
        int num_classes = 10;
        LinearImpl model = new LinearImpl(784, num_classes);
        SGD optimizer = new SGD(model.parameters(), new SGDOptions(0.01));
        CrossEntropyLossImpl loss_fn = new CrossEntropyLossImpl();

        // 模拟数据加载器
        for (int batch_idx = 0; batch_idx < 5; batch_idx++) {
            Tensor data = torch.randn(64, 784);
            Tensor target = torch.randint(0, num_classes, new LongArrayRef(64));
            
            System.out.println("Batch " + batch_idx + ", data shape: " + shapeToString(data.sizes()));
            System.out.println("Batch " + batch_idx + ", target shape: " + shapeToString(target.sizes()));
            
            // 训练步骤
            optimizer.zero_grad();
            Tensor predictions = model.forward(data.to(ScalarType.Float));
            Tensor batch_loss = loss_fn.forward(predictions, target.to(ScalarType.Long));
            batch_loss.backward();
            optimizer.step();
            
            if (batch_idx % 2 == 0) {
                System.out.println("Batch " + batch_idx + ", Loss: " + batch_loss.item_float());
            }
        }

        // 08 - 各种优化器示例
        System.out.println("\n=== 08 - 各种优化器示例 ===");
        // SGD
        SGD optimizer_01 = new SGD(model.parameters(), new SGDOptions(0.01));
        System.out.println("SGD优化器: " + optimizer_01);
        
        // Adam
        Adam optimizer_02 = new Adam(model.parameters(), new AdamOptions(0.001));
        System.out.println("Adam优化器: " + optimizer_02);
        
        // 带有动量和权重衰减的SGD
        SGDOptions sgdOptions = new SGDOptions(0.01);
        sgdOptions.momentum().put(0.9);
        sgdOptions.weight_decay().put(1e-4);
        SGD optimizer_03 = new SGD(model.parameters(), sgdOptions);
        System.out.println("带动量和权重衰减的SGD: " + optimizer_03);
        
        // 自定义betas和权重衰减的Adam
        AdamOptions adamOptions = new AdamOptions(0.001);
        adamOptions.betas().put(new DoublePointer(0.9, 0.999));
        adamOptions.weight_decay().put(1e-5);
        Adam optimizer_04 = new Adam(model.parameters(), adamOptions);
        System.out.println("自定义Adam: " + optimizer_04);

        // 06 - BCEWithLogitsLoss示例
        System.out.println("\n=== 06 - BCEWithLogitsLoss示例 ===");
        BCEWithLogitsLossImpl loss_fn_bce_logits = new BCEWithLogitsLossImpl();
        
        Tensor predictions_logits_bin = torch.randn(new LongArrayRef(new LongPointer(4,1))).requires_grad_(true);
        var doubles = new Double[]{1.0, 0.0, 0.0, 1.0};
        var size = 4L;
        var ref = new DoubleArrayRef( new DoublePointer(doubles), size);
        Tensor targets_bin = torch.tensor(ref).view(4, -1);
        
        Tensor loss_bce = loss_fn_bce_logits.forward(predictions_logits_bin, targets_bin);
        System.out.println("BCE With Logits Loss: " + loss_bce.item_float());

        // 05 - CrossEntropyLoss示例
        System.out.println("\n=== 05 - CrossEntropyLoss示例 ===");
        CrossEntropyLossImpl loss_fn_ce = new CrossEntropyLossImpl();
        
        Tensor predictions_logits = torch.randn(new LongArrayRef(new LongPointer(3,5))).requires_grad_(true);
        Tensor targets_classes = torch.tensor(new LongArrayRef(new LongPointer(new long[]{1, 0, 4}),3)).to(ScalarType.Long);
        
        Tensor loss_ce = loss_fn_ce.forward(predictions_logits, targets_classes);
        System.out.println("Cross-Entropy Loss: " + loss_ce.item_float());
        
        loss_ce.backward();
        System.out.println("预测梯度: " + predictions_logits.grad());

        // 04 - L1Loss示例
        System.out.println("\n=== 04 - L1Loss示例 ===");
        L1LossImpl loss_fn_l1 = new L1LossImpl();

        var dou = new Double[][]{{1.0}, {2.5}, {0.0}};
        var reff = new LongArrayRef(new DoublePointer(dou),new LongPointer(3,1))
        Tensor predictions_04 = torch.tensor(reff).requires_grad_(true);

        var dou2 = new Double[][]{
                {1.2}, {2.2}, {0.5}
        };
        Tensor targets_04 = torch.tensor(new LongArrayRef(new DoublePointer(dou2),new LongPointer(3,1)));
        
        Tensor loss_l1 = loss_fn_l1.forward(predictions_04, targets_04);
        System.out.println("L1 Loss: " + loss_l1.item_float());

        // 03 - MSELoss示例
        System.out.println("\n=== 03 - MSELoss示例 ===");
        MSELossImpl loss_fn_03 = new MSELossImpl();
        
        Tensor predictions_03 = torch.randn(new LongArrayRef(new LongPointer(3,1))).requires_grad_(true);
        Tensor targets_03 = torch.randn(new LongArrayRef(new LongPointer(3,1)));
        
        Tensor loss_03 = loss_fn_03.forward(predictions_03, targets_03);
        System.out.println("MSE Loss: " + loss_03.item_float());
        
        loss_03.backward();
        System.out.println("预测梯度: " + predictions_03.grad());

        // 01 - Sequential模型示例（方法1：直接传递模块）
        System.out.println("\n=== 01 - Sequential模型示例（方法1）===");
        int input_size = 784;
        int hidden_size = 128;
        int output_size = 10;
        
        // 创建Sequential模型
        SequentialImpl model_v1 = new SequentialImpl();
        model_v1.push_back(new LinearImpl(input_size, hidden_size));
        model_v1.push_back(new ReLUImpl());
        model_v1.push_back(new LinearImpl(hidden_size, output_size));
        
        System.out.println("Model V1 (Unnamed Layers):");
        System.out.println(model_v1);
        
        // 测试模型
        Tensor dummy_input_02 = randn(64, input_size).to(ScalarType.Float);
        Tensor output_02 = model_v1.forward(dummy_input_02);
        System.out.println("\nOutput shape: " + shapeToString(output_02.sizes()));

        // 清理资源
        dummy_input.close();
        dummy_labels.close();
        outputs.close();
        loss.close();
        model.close();
        optimizer.close();
        loss_fn.close();
        optimizer_01.close();
        optimizer_02.close();
        optimizer_03.close();
        optimizer_04.close();
        predictions_logits_bin.close();
        targets_bin.close();
        loss_bce.close();
        predictions_logits.close();
        targets_classes.close();
        loss_ce.close();
        predictions_04.close();
        targets_04.close();
        loss_l1.close();
        predictions_03.close();
        targets_03.close();
        loss_03.close();
        dummy_input_02.close();
        output_02.close();



        var dou3 = new double[][]{{1.0}, {2.5}, {0.0}};
        var dd = new DoublePointer(convert2DDoubleArrayToBuffer(dou3));
        var reff2 = new DoubleArrayRef(dd,new DoublePointer(3,1))
        Tensor predictions_042 = torch.tensor(reff2).requires_grad_(true);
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



    /**
     * 二维 double 数组转 DoubleBuffer（直接内存缓冲区）
     * @param multiDimArray 二维 double 数组（要求每行长度一致）
     * @return 展平后的 DoubleBuffer（默认大端序，可根据需求调整）
     */
    public static DoubleBuffer convert2DDoubleArrayToBuffer(double[][] multiDimArray) {
        // 校验输入
        if (multiDimArray == null || multiDimArray.length == 0) {
            throw new IllegalArgumentException("二维数组不能为空");
        }
        int rows = multiDimArray.length;
        int cols = multiDimArray[0].length;
        for (double[] row : multiDimArray) {
            if (row == null || row.length != cols) {
                throw new IllegalArgumentException("二维数组每行长度必须一致");
            }
        }

        // 1. 展平二维数组为一维数组
        double[] flatArray = new double[rows * cols];
        int index = 0;
        for (double[] row : multiDimArray) {
            System.arraycopy(row, 0, flatArray, index, cols);
            index += cols;
        }

        // 2. 创建 DoubleBuffer（两种方式可选）
        // 方式1：直接内存缓冲区（推荐，减少堆内存拷贝，适合大数组）
        DoubleBuffer buffer = ByteBuffer
                .allocateDirect(flatArray.length * Double.BYTES) // 1 double = 8 字节
                .order(ByteOrder.nativeOrder()) // 使用系统原生字节序（避免跨平台问题）
                .asDoubleBuffer();
        buffer.put(flatArray); // 将一维数组写入缓冲区

        // 方式2：包装堆数组（缓冲区和数组共享内存，修改一方会影响另一方）
        // DoubleBuffer buffer = DoubleBuffer.wrap(flatArray);

        return buffer;
    }
}
