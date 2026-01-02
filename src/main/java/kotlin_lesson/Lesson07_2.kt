package lesson

import org.bytedeco.javacpp.LongPointer
import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch.*

// SimpleRNNModel类实现
class SimpleRNNModel(inputDim: Long, hiddenDim: Long, outputDim: Long, numRnnLayers: Long) : Module("SimpleRNNModel") {
    private val rnn: RNNImpl
    private val fc: LinearImpl
    private val numRnnLayers: Long
    private val hiddenDim: Long

    init {
        this.numRnnLayers = numRnnLayers
        this.hiddenDim = hiddenDim

        // 定义RNN层
        val rnnOptions = RNNOptions(inputDim, hiddenDim)
        rnnOptions.num_layers().put(numRnnLayers)
        rnnOptions.batch_first().put(true) // 确保输入形状是 (batch, seq_len, input_size)
        rnnOptions.nonlinearity().put(kTanh()) // 默认激活函数
        this.rnn = register_module("rnn", RNNImpl(rnnOptions))

        // 定义输出层（全连接层）
        this.fc = register_module("fc", LinearImpl(hiddenDim, outputDim))
    }

    fun forward(x: Tensor): Tensor {
        // 初始化隐藏状态为零
        // 形状: (num_layers, batch_size, hidden_size)
        val batchSize = x.size(0)
        val h0 = torch.zeros(LongArrayRef(numRnnLayers, batchSize, hiddenDim)).to(x.device(), x.dtype())

        // 通过RNN层传递数据
        // rnn_out 形状: (batch_size, seq_len, hidden_size)
        // hn 形状: (num_layers, batch_size, hidden_size)
        val rnnOutput = rnn.forward(x, h0)
        val rnnOut = rnnOutput.get0()
        val hn = rnnOutput.get1()

        // 我们只需要最后一层、最后一个时间步的隐藏状态
        // hn 包含所有层的最终隐藏状态。
        // hn[-1] 获取最后一层的最终隐藏状态。
        // hn[-1] 的形状: (batch_size, hidden_size)
        val lastLayerHiddenState = hn.slice(0, LongOptional(numRnnLayers - 1), LongOptional(numRnnLayers), 1L)
        val squeezedState = lastLayerHiddenState.squeeze(0)

        // 将最后一个隐藏状态通过全连接层
        // out 形状: (batch_size, output_dim)
        val out = fc.forward(squeezedState)

        // 关闭临时张量
        h0.close()
        rnnOut.close()
        hn.close()
        lastLayerHiddenState.close()
        squeezedState.close()

        return out
    }
}

// SimpleCNNz类实现
class SimpleCNNzs(numClasses: Long) : Module("SimpleCNNz") {
    private val conv1: Conv2dImpl
    private val relu1: ReLUImpl
    private val pool1: MaxPool2dImpl
    private val conv2: Conv2dImpl
    private val relu2: ReLUImpl
    private val pool2: MaxPool2dImpl
    private val fc: LinearImpl

    init {
        val padding = 1L
        val paddingPointer = LongPointer(padding, padding)
        // 定义卷积层和池化层
        val conv1Options = Conv2dOptions(1L, 16L, LongPointer(3))
        conv1Options.stride().put(1)
        conv1Options.padding().put(paddingPointer)
        this.conv1 = register_module("conv1", Conv2dImpl(conv1Options))

        this.relu1 = register_module("relu1", ReLUImpl())

        val pool1Options = MaxPool2dOptions(LongPointer(2))
        pool1Options.stride().put(2)
        this.pool1 = register_module("pool1", MaxPool2dImpl(pool1Options))

        val conv2Options = Conv2dOptions(16L, 32L, LongPointer(3))
        conv2Options.stride().put(1)
        conv2Options.padding().put(paddingPointer)
        this.conv2 = register_module("conv2", Conv2dImpl(conv2Options))

        this.relu2 = register_module("relu2", ReLUImpl())

        val pool2Options = MaxPool2dOptions(LongPointer(2))
        pool2Options.stride().put(2)
        this.pool2 = register_module("pool2", MaxPool2dImpl(pool2Options))

        // 定义全连接层
        this.fc = register_module("fc", LinearImpl(32 * 7 * 7, numClasses))
        
        // 释放指针资源
        paddingPointer.close()
    }

    fun forward(input: Tensor): Tensor {
        // 应用第一个卷积块
        var out = conv1.forward(input)
        out = relu1.forward(out)
        out = pool1.forward(out)

        // 应用第二个卷积块
        out = conv2.forward(out)
        out = relu2.forward(out)
        out = pool2.forward(out)

        // 展平卷积层的输出
        // -1 表示推断批次大小
        out = out.view(out.size(0), -1)

        // 应用全连接层
        out = fc.forward(out)

        return out
    }
}

// SimpleRNN类实现
class SimpleRNNs(inputSize: Long, hiddenSize: Long, outputSize: Long, numLayers: Long) : Module("SimpleRNN") {
    private val rnn: RNNImpl
    private val fc: LinearImpl
    private val numLayers: Long
    private val hiddenSize: Long

    init {
        this.numLayers = numLayers
        this.hiddenSize = hiddenSize

        // 定义RNN层
        val rnnOptions = RNNOptions(inputSize, hiddenSize)
        rnnOptions.num_layers().put(numLayers)
        rnnOptions.batch_first().put(false) // 默认值，输入格式为: (序列长度, 批次, 输入特征)
        this.rnn = register_module("rnn", RNNImpl(rnnOptions))

        // 定义全连接层
        this.fc = register_module("fc", LinearImpl(hiddenSize, outputSize))
    }

    fun forward(x: Tensor, h0: Tensor? = null): RNNOutput {
        // x 形状: (序列长度, 批次, 输入特征)

        // 如果未提供，则初始化隐藏状态
        val hiddenState = h0 ?: torch.zeros(LongArrayRef(numLayers, x.size(1), hiddenSize)).to(x.device(), x.dtype())

        // 数据通过RNN层
        // out 形状: (序列长度, 批次, 隐藏尺寸) -> 包含每个时间步的输出特征
        // hn 形状: (层数 * 方向数, 批次, 隐藏尺寸) -> 包含最终隐藏状态
        val rnnOutput = rnn.forward(x, hiddenState)
        val out = rnnOutput.get0() // output
        val hn = rnnOutput.get1() // hidden state

        // 我们可以选择使用最后一个时间步的输出
        // out[-1] 形状: (批次, 隐藏尺寸)
        // 或者，如果需要，处理整个序列 'out'
        val outLastStep = out.slice(0, LongOptional(out.size(0) - 1), LongOptional(out.size(0)), 1L)
        val squeezedOut = outLastStep.squeeze(0)

        // 将最后一个时间步的输出通过线性层
        val finalOutput = fc.forward(squeezedOut)
        // finalOutput 形状: (批次, 输出尺寸)

        // 关闭临时张量
        out.close()
        outLastStep.close()
        squeezedOut.close()
        if (h0 == null) hiddenState.close()

        return RNNOutput(finalOutput, hn) // 返回最终输出和最后一个隐藏状态
    }
}

// 辅助类用于存储RNN输出和隐藏状态
class RNNOutput(val output: Tensor, val hiddenState: Tensor) : AutoCloseable {
    fun getOutput(): Tensor {
        return output
    }

    fun getHiddenState(): Tensor {
        return hiddenState
    }

    override fun close() {
        output.close()
        hiddenState.close()
    }
}

object Lesson07_2 {
    @JvmStatic
    fun main(args: Array<String>) {
        try {
            PointerScope().use { scope ->
                // 06
                // 定义参数
                val inputFeatures = 10L // 例如，字符/单词的嵌入维度
                val hiddenNodes = 20L
                val outputClasses = 5L // 例如，根据序列预测5个类别之一
                val sequenceLength = 15L
                val batchSize = 4L

                // 实例化模型
                val rnnModel = scala_lesson.SimpleRNNs(inputFeatures, hiddenNodes, outputClasses, 1L)

                // 创建虚拟输入批次（序列长度，批次大小，输入特征）
                // requires_grad=False 用于演示
                var dummyInputRnn = torch.randn(LongArrayRef(sequenceLength, batchSize, inputFeatures))
                        .to(ScalarType.Float)
                dummyInputRnn.requires_grad_(false)

                // 执行前向传播（不提供h0，它将被初始化）
                var rnnOutput = rnnModel.forward(dummyInputRnn, null)

                // 打印输入和输出形状
                println("Input sequence shape: " + getShapeString(dummyInputRnn))
                println("Output prediction shape: " + getShapeString(rnnOutput.getOutput()))
                println("Final hidden state shape: " + getShapeString(rnnOutput.getHiddenState()))

                // 关闭临时张量
                dummyInputRnn.close()
                rnnOutput.close()

                // 05
                // 实例化模型
                val cnnModel = scala_lesson.SimpleCNNzs(10L)

                // 创建虚拟输入批次（例如，4张图像，1通道，28x28像素）
                // requires_grad=False，因为我们只是进行前向传播演示
                var dummyInputCnn = torch.randn(LongArrayRef(4L, 1L, 28L, 28L))
                        .to(ScalarType.Float)
                dummyInputCnn.requires_grad_(false)

                // 执行前向传播
                var outputCnn = cnnModel.forward(dummyInputCnn)

                // 打印输入和输出形状
                println("\nInput shape: " + getShapeString(dummyInputCnn))
                println("Output shape: " + getShapeString(outputCnn))

                // 关闭临时张量
                dummyInputCnn.close()
                outputCnn.close()

                // 04
                // 示例：定义一个 LSTM 层
                val inputSize = 10L
                val hiddenSize = 20L
                val numLayers = 2L

                // 定义LSTM层
                val lstmOptions = LSTMOptions(inputSize, hiddenSize)
                lstmOptions.num_layers().put(numLayers)
                lstmOptions.batch_first().put(true)
                val lstmLayer = LSTMImpl(lstmOptions)

                // 示例输入 (batch_size, seq_length, input_size)
                val batchSize02 = 5L
                val seqLength = 15L
                var dummyInput = torch.randn(LongArrayRef(batchSize02, seqLength, inputSize))
                        .to(ScalarType.Float)

                // 前向传播需要初始隐藏状态和单元状态 (h_0, c_0)
                // 如果不提供，它们默认为零。
                // 形状： (num_layers * num_directions, batch_size, hidden_size)
                var h0 = torch.randn(LongArrayRef(numLayers, batchSize02, hiddenSize))
                        .to(ScalarType.Float)
                var c0 = torch.randn(LongArrayRef(numLayers, batchSize02, hiddenSize))
                        .to(ScalarType.Float)

                // 前向传播
                var lstmOutput = lstmLayer.forward(dummyInput, T_TensorTensor_T(h0, c0))

                // 打印结果形状
                println("\nLSTM Output shape: " + getShapeString(lstmOutput.get0()))
                println("LSTM Final Hidden State shape: " + getShapeString(lstmOutput.get1().get0()))
                println("LSTM Final Cell State shape: " + getShapeString(lstmOutput.get1().get1()))

                // 关闭临时张量
                dummyInput.close()
                h0.close()
                c0.close()
                lstmOutput.close()

                // 05
                // 示例：定义一个 GRU 层
                val gruOptions = GRUOptions(inputSize, hiddenSize)
                gruOptions.num_layers().put(numLayers)
                gruOptions.batch_first().put(true)
                val gruLayer = GRUImpl(gruOptions)

                // 前向传播需要初始隐藏状态 (h_0)
                // 如果不提供，它默认为零。
                // 形状： (num_layers * num_directions, batch_size, hidden_size)
                var h0Gru = torch.randn(LongArrayRef(numLayers, batchSize02, hiddenSize))
                        .to(ScalarType.Float)

                // 重新创建输入张量
                dummyInput = torch.randn(LongArrayRef(batchSize02, seqLength, inputSize))
                        .to(ScalarType.Float)

                // 前向传播
                var gruOutput = gruLayer.forward(dummyInput, h0Gru)

                // 打印结果形状
                println("\nGRU Output shape: " + getShapeString(gruOutput.get0()))
                println("GRU Final Hidden State shape: " + getShapeString(gruOutput.get1()))

                // 关闭临时张量
                dummyInput.close()
                h0Gru.close()
                gruOutput.close()

                // 调用mains方法演示其他功能
                mains()

            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    private fun mains() {
        try {
            PointerScope().use { scope ->
                // 03
                // 示例参数
                val seqLen = 20L // 最长序列长度
                val batchSize = 32L // 批次中的序列数量
                val inputFeatures = 100L // 每个词嵌入的维度
                val hiddenSize = 50L // RNN的示例隐藏大小

                // 创建一个批次维度在前的虚拟输入张量
                // 形状: (批次大小, 序列长度, 输入特征)
                var rnnInputBatchFirst = torch.randn(LongArrayRef(batchSize, seqLen, inputFeatures))
                        .to(ScalarType.Float)

                // 使用 batch_first=True 初始化RNN层
                val rnnOptions = RNNOptions(inputFeatures, hiddenSize)
                rnnOptions.batch_first().put(true)
                val rnnLayer = RNNImpl(rnnOptions)

                // 将输入通过层（输出形状也将是批次维度在前）
                var rnnOutput = rnnLayer.forward(rnnInputBatchFirst, null)

                println("\n批次维度优先的RNN输入形状: " + getShapeString(rnnInputBatchFirst))
                println("批次维度优先的RNN输出形状: " + getShapeString(rnnOutput.get0()))

                // 关闭临时张量
                rnnInputBatchFirst.close()
                rnnOutput.close()

                // 02
                // 示例参数
                val seqLen2 = 20L // 最长序列长度
                val batchSize2 = 32L // 批次中的序列数量
                val inputFeatures2 = 100L // 每个词嵌入的维度

                // 创建一个虚拟输入张量（例如，用随机数填充）
                // 形状: (序列长度, 批次大小, 输入特征)
                var rnnInput = torch.randn(LongArrayRef(seqLen2, batchSize2, inputFeatures2))

                println("\n标准RNN输入形状: " + getShapeString(rnnInput))

                // 关闭临时张量
                rnnInput.close()

                // 01
                // --- 示例用法 ---

                // 定义模型参数
                val INPUT_DIM = 10L // 输入特征维度（例如，嵌入大小）
                val HIDDEN_DIM = 20L // 隐藏状态维度
                val OUTPUT_DIM = 5L // 输出维度（例如，类别数量）
                val NUM_LAYERS = 1L // RNN层数

                // 创建模型
                val model = scala_lesson.SimpleRNNModel(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, NUM_LAYERS)
                print("\n模型结构: ")
                print(model)

                // 创建一些虚拟输入数据
                val BATCH_SIZE = 4L
                val SEQ_LEN = 15L
                var dummyInput = torch.randn(LongArrayRef(BATCH_SIZE, SEQ_LEN, INPUT_DIM))
                        .to(ScalarType.Float) // 形状: (batch, seq, feature)

                // 执行前向传播
                var output02 = model.forward(dummyInput)

                // 打印输入和输出形状
                print("\n输入形状: " + getShapeString(dummyInput))
                print(" 输出形状: " + getShapeString(output02))

                // 关闭临时张量
                dummyInput.close()
                output02.close()

            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    // 辅助方法：获取张量形状的字符串表示
    private fun getShapeString(tensor: Tensor): String {
        val sizes = tensor.sizes()
        val sb = StringBuilder("(")
        for (i in 0 until sizes.size()) {
            if (i > 0) sb.append(", ")
            sb.append(sizes[i])
        }
        sb.append(")")
        return sb.toString()
    }
}
