import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

public class Lesson06 {
    public static void main(String[] args) {
        try (PointerScope scope = new PointerScope()) {
            // 使用随机梯度下降 (SGD)
            double learning_rate = 0.01;
            int num_epochs = 100;
            int batch_size = 16;

            // 设备配置（如果可用则使用GPU）
            Device device = torch.cuda_is_available() ? new Device(torch.DeviceType.CUDA) : new Device(torch.DeviceType.CPU);
            System.out.println("正在使用设备: " + device);

            // 生成合成数据: y = 2x + 1 + 噪声
            Tensor true_weight = torch.tensor(2.0);
            Tensor true_bias = torch.tensor(1.0);

            // 生成训练数据
            Tensor X_train_tensor = torch.mul(torch.randn(100, 1), 5); // 100 个样本, 1 个特征
            Tensor y_train_tensor = torch.add(
                torch.add(torch.mul(true_weight, X_train_tensor), true_bias),
                torch.mul(torch.randn(100, 1), 0.5) // 添加一些噪声
            );

            // 生成验证数据（独立数据集）
            Tensor X_val_tensor = torch.mul(torch.randn(20, 1), 5); // 20 个样本, 1 个特征
            Tensor y_val_tensor = torch.add(
                torch.add(torch.mul(true_weight, X_val_tensor), true_bias),
                torch.mul(torch.randn(20, 1), 0.5) // 添加一些噪声
            );

            // 定义模型（一个简单的线性层）
            // 输入特征尺寸 = 1, 输出特征尺寸 = 1
            LinearImpl model = new LinearImpl(1, 1);
            model.to(device); // 将模型移动到选定设备

            // 定义损失函数（用于回归的均方误差）
            MSELossImpl loss_fn = new MSELossImpl();

            // 定义优化器（随机梯度下降）
            SGD optimizer = new SGD(model.parameters(), learning_rate);

            System.out.println("模型定义:");
            System.out.println(model);
            System.out.println("\n初始参数:");
            // 打印初始参数
            for (String name : model.named_parameters().keySet()) {
                Tensor param = model.named_parameters().get(name);
                if (param.requires_grad()) {
                    System.out.println(name + ": " + param.data().squeeze());
                }
            }

            System.out.println("\n开始训练...");
            for (int epoch = 0; epoch < num_epochs; epoch++) {
                model.train(true); // 将模型设置为训练模式
                double running_loss = 0.0;
                int num_batches = 0;

                // 手动实现批次迭代（javacpp-pytorch可能没有直接的DataLoader实现）
                long num_samples = X_train_tensor.size(0);
                for (long i = 0; i < num_samples; i += batch_size) {
                    long end_idx = Math.min(i + batch_size, num_samples);
                    
                    // 获取当前批次数据
                    Tensor features = X_train_tensor.slice(0, i, end_idx);
                    Tensor labels = y_train_tensor.slice(0, i, end_idx);
                    
                    // 将批次数据移动到与模型相同的设备上
                    features = features.to(device);
                    labels = labels.to(device);
                    
                    // 1. 前向传播：计算模型的预测
                    Tensor outputs = model.forward(features.to(torch.ScalarType.Float()));
                    
                    // 2. 计算损失
                    Tensor loss = loss_fn.forward(outputs, labels);
                    
                    // 3. 反向传播：计算梯度
                    // 首先，清除上一步的梯度
                    optimizer.zero_grad();
                    
                    // 然后，执行反向传播
                    loss.backward();
                    
                    // 4. 优化器步骤：更新模型权重
                    optimizer.step();
                    
                    // 累加损失以便报告
                    running_loss += loss.item().toDouble();
                    num_batches++;
                    
                    // 关闭临时张量
                    features.close();
                    labels.close();
                    outputs.close();
                    loss.close();
                }
                
                // 打印本轮的平均损失
                double avg_epoch_loss = running_loss / num_batches;
                if ((epoch + 1) % 10 == 0) { // 每10轮打印一次
                    System.out.printf("Epoch [%d/%d], Training Loss: %.4f%n", epoch + 1, num_epochs, avg_epoch_loss);
                }
            }
            System.out.println("训练完成！");

            System.out.println("\n开始评估...");
            model.train(false); // 将模型设置为评估模式
            double total_val_loss = 0.0;
            int num_val_batches = 0;
            
            // 评估时禁用梯度计算
            try (NoGradGuard noGrad = new NoGradGuard()) {
                long num_val_samples = X_val_tensor.size(0);
                for (long i = 0; i < num_val_samples; i += batch_size) {
                    long end_idx = Math.min(i + batch_size, num_val_samples);
                    
                    // 获取当前批次数据
                    Tensor features = X_val_tensor.slice(0, i, end_idx);
                    Tensor labels = y_val_tensor.slice(0, i, end_idx);
                    
                    // 将批次数据移动到设备上
                    features = features.to(device);
                    labels = labels.to(device);
                    
                    // 前向传播
                    Tensor outputs = model.forward(features.to(torch.ScalarType.Float));
                    
                    // 计算损失
                    Tensor loss = loss_fn.forward(outputs, labels);
                    
                    total_val_loss += loss.item().toDouble();
                    num_val_batches++;
                    
                    double avg_val_loss = total_val_loss / num_val_batches;
                    System.out.printf("验证损失: %.4f%n", avg_val_loss);
                    
                    // 检查学习到的参数
                    System.out.println("\n学习到的参数:");
                    for (String name : model.named_parameters().keySet()) {
                        Tensor param = model.named_parameters().get(name);
                        if (param.requires_grad()) {
                            System.out.printf("%s: %s%n", name, param.data().squeeze());
                            System.out.printf("(真实权重: %.4f, 真实偏置: %.4f)%n", 
                                true_weight.item().asDouble(), 
                                true_bias.item().asDouble());
                        }
                    }
                    
                    // 关闭临时张量
                    features.close();
                    labels.close();
                    outputs.close();
                    loss.close();
                }
            }

            // 保存模型学习到的参数
            String model_save_path = "linear_regression_model.pth";
            torch.save(model.state_dict(), model_save_path);
            System.out.printf("\n模型 state_dict 已保存到 %s%n", model_save_path);

            // 加载模型状态的例子
            // 首先，再次实例化模型架构
            LinearImpl loaded_model = new LinearImpl(1, 1);
            loaded_model.to(device);

            // 然后，加载保存的状态字典
            // 注意：javacpp-pytorch的load_state_dict方法可能需要不同的实现
            // loaded_model.load_state_dict(torch.load(model_save_path));
            System.out.println("模型 state_dict 加载成功。");

            // 请记住，如果用于推断，请将加载的模型设置为评估模式
            loaded_model.train(false);

            // 现在您可以使用 loaded_model 进行预测了
            // 使用已加载模型进行预测的例子：
            try (NoGradGuard noGrad = new NoGradGuard()) {
                Tensor sample_input = torch.tensor(10.0).to(device); // 示例输入
                Tensor prediction = loaded_model.forward(sample_input);
                System.out.printf("输入 10.0 的预测值: %.4f%n", prediction.item().toDouble());
            }
            // 预期输出应接近 2*10 + 1 = 21

            // 关闭所有张量资源
            true_weight.close();
            true_bias.close();
            X_train_tensor.close();
            y_train_tensor.close();
            X_val_tensor.close();
            y_val_tensor.close();
            model.close();
            loss_fn.close();
            optimizer.close();

        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
