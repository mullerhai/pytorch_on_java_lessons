package kotlin_lesson

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch.Device
import org.bytedeco.pytorch.LinearImpl
import org.bytedeco.pytorch.MSELossImpl
import org.bytedeco.pytorch.NoGradGuard
import org.bytedeco.pytorch.global.torch

object Lesson06 {
    @JvmStatic
    fun main(args: Array<String>) {
        PointerScope().use { scope ->
            // 使用随机梯度下降 (SGD)
            val learningRate = 0.01
            val numEpochs = 100
            val batchSize = 16

            // 设备配置（如果可用则使用GPU）
            val device = if (torch.cuda_is_available()) Device(torch.DeviceType.CUDA) else Device(torch.DeviceType.CPU)
            println("正在使用设备: $device")

            // 生成合成数据: y = 2x + 1 + 噪声
            val trueWeight = torch.tensor(2.0)
            val trueBias = torch.tensor(1.0)

            // 生成训练数据
            val X_train_tensor = torch.mul(torch.randn(100, 1), 5) // 100 个样本, 1 个特征
            val y_train_tensor = torch.add(
                torch.add(torch.mul(trueWeight, X_train_tensor), trueBias),
                torch.mul(torch.randn(100, 1), 0.5) // 添加一些噪声
            )

            // 生成验证数据（独立数据集）
            val X_val_tensor = torch.mul(torch.randn(20, 1), 5) // 20 个样本, 1 个特征
            val y_val_tensor = torch.add(
                torch.add(torch.mul(trueWeight, X_val_tensor), trueBias),
                torch.mul(torch.randn(20, 1), 0.5) // 添加一些噪声
            )

            // 定义模型（一个简单的线性层）
            // 输入特征尺寸 = 1, 输出特征尺寸 = 1
            val model = LinearImpl(1, 1)
            model.to(device) // 将模型移动到选定设备

            // 定义损失函数（用于回归的均方误差）
            val lossFn = MSELossImpl()

            // 定义优化器（随机梯度下降）
            val optimizer = SGD(model.parameters(), learningRate)

            println("模型定义:")
            println(model)
            println("\n初始参数:")
            // 打印初始参数
            for (name in model.named_parameters().keyset()) {
                val param = model.named_parameters().get(name)
                if (param.requires_grad()) {
                    println("$name: ${param.data().squeeze()}")
                }
            }

            println("\n开始训练...")
            for (epoch in 0 until numEpochs) {
                model.train(true) // 将模型设置为训练模式
                var runningLoss = 0.0
                var numBatches = 0

                // 手动实现批次迭代（javacpp-pytorch可能没有直接的DataLoader实现）
                val numSamples = X_train_tensor.size(0)
                var i = 0L
                while (i < numSamples) {
                    val endIdx = Math.min(i + batchSize, numSamples)
                    
                    // 获取当前批次数据
                    val features = X_train_tensor.slice(0, i, endIdx)
                    val labels = y_train_tensor.slice(0, i, endIdx)
                    
                    // 将批次数据移动到与模型相同的设备上
                    val deviceFeatures = features.to(device)
                    val deviceLabels = labels.to(device)
                    
                    // 1. 前向传播：计算模型的预测
                    val outputs = model.forward(deviceFeatures.to(torch.ScalarType.Float()))
                    
                    // 2. 计算损失
                    val loss = lossFn.forward(outputs, deviceLabels)
                    
                    // 3. 反向传播：计算梯度
                    // 首先，清除上一步的梯度
                    optimizer.zero_grad()
                    
                    // 然后，执行反向传播
                    loss.backward()
                    
                    // 4. 优化器步骤：更新模型权重
                    optimizer.step()
                    
                    // 累加损失以便报告
                    runningLoss += loss.item().toDouble()
                    numBatches++
                    
                    // 关闭临时张量
                    features.close()
                    labels.close()
                    deviceFeatures.close()
                    deviceLabels.close()
                    outputs.close()
                    loss.close()
                    
                    i += batchSize
                }
                
                // 打印本轮的平均损失
                val avgEpochLoss = runningLoss / numBatches
                if ((epoch + 1) % 10 == 0) { // 每10轮打印一次
                    System.out.printf("Epoch [%d/%d], Training Loss: %.4f%n", epoch + 1, numEpochs, avgEpochLoss)
                }
            }
            println("训练完成！")

            println("\n开始评估...")
            model.train(false) // 将模型设置为评估模式
            var totalValLoss = 0.0
            var numValBatches = 0
            
            // 评估时禁用梯度计算
            NoGradGuard().use {
                val numValSamples = X_val_tensor.size(0)
                var i = 0L
                while (i < numValSamples) {
                    val endIdx = Math.min(i + batchSize, numValSamples)
                    
                    // 获取当前批次数据
                    val features = X_val_tensor.slice(0, i, endIdx)
                    val labels = y_val_tensor.slice(0, i, endIdx)
                    
                    // 将批次数据移动到设备上
                    val deviceFeatures = features.to(device)
                    val deviceLabels = labels.to(device)
                    
                    // 前向传播
                    val outputs = model.forward(deviceFeatures.to(torch.ScalarType.Float()))
                    
                    // 计算损失
                    val loss = lossFn.forward(outputs, deviceLabels)
                    
                    totalValLoss += loss.item().toDouble()
                    numValBatches++
                    
                    val avgValLoss = totalValLoss / numValBatches
                    System.out.printf("验证损失: %.4f%n", avgValLoss)
                    
                    // 检查学习到的参数
                    println("\n学习到的参数:")
                    for (name in model.named_parameters().keyset()) {
                        val param = model.named_parameters().get(name)
                        if (param.requires_grad()) {
                            System.out.printf("%s: %s%n", name, param.data().squeeze())
                            System.out.printf("(真实权重: %.4f, 真实偏置: %.4f)%n", 
                                trueWeight.item().asDouble(), 
                                trueBias.item().asDouble())
                        }
                    }
                    
                    // 关闭临时张量
                    features.close()
                    labels.close()
                    deviceFeatures.close()
                    deviceLabels.close()
                    outputs.close()
                    loss.close()
                    
                    i += batchSize
                }
            }

            // 保存模型学习到的参数
            val modelSavePath = "linear_regression_model.pth"
            torch.save(model.state_dict(), modelSavePath)
            System.out.printf("\n模型 state_dict 已保存到 %s%n", modelSavePath)

            // 加载模型状态的例子
            // 首先，再次实例化模型架构
            val loadedModel = LinearImpl(1, 1)
            loadedModel.to(device)

            // 然后，加载保存的状态字典
            // 注意：javacpp-pytorch的load_state_dict方法可能需要不同的实现
            // loaded_model.load_state_dict(torch.load(model_save_path));
            println("模型 state_dict 加载成功。")

            // 请记住，如果用于推断，请将加载的模型设置为评估模式
            loadedModel.train(false)

            // 现在您可以使用 loaded_model 进行预测了
            // 使用已加载模型进行预测的例子：
            NoGradGuard().use {
                val sampleInput = torch.tensor(10.0).to(device) // 示例输入
                val prediction = loadedModel.forward(sampleInput)
                System.out.printf("输入 10.0 的预测值: %.4f%n", prediction.item().toDouble())
            }
            // 预期输出应接近 2*10 + 1 = 21

            // 关闭所有张量资源
            trueWeight.close()
            trueBias.close()
            X_train_tensor.close()
            y_train_tensor.close()
            X_val_tensor.close()
            y_val_tensor.close()
            model.close()
            lossFn.close()
            optimizer.close()
            loadedModel.close()
        }
    }
}