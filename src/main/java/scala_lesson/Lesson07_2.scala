package scala_lesson

import lesson.{RNNOutput, SimpleCNNzs, SimpleRNNModel, SimpleRNNs}
import org.bytedeco.javacpp.{LongPointer, PointerScope}
import org.bytedeco.pytorch.{Module, *}
import org.bytedeco.pytorch.global.torch

import java.util

// SimpleRNNModel类实现
class SimpleRNNModel(inputDim: Long, private val hiddenDim: Long, outputDim: Long, private val numRnnLayers: Long) extends Module("SimpleRNNModel") { // 定义RNN层
  val rnnOptions = new RNNOptions(inputDim, hiddenDim)
  rnnOptions.num_layers.put(numRnnLayers)
  rnnOptions.batch_first.put(true) // 确保输入形状是 (batch, seq_len, input_size)
  rnnOptions.nonlinearity.put(new kTanh) // 默认激活函数
  this.rnn = register_module("rnn", new RNNImpl(rnnOptions))
  // 定义输出层（全连接层）
  this.fc = register_module("fc", new LinearImpl(hiddenDim, outputDim))
  final private var rnn: RNNImpl = null
  final private var fc: LinearImpl = null

  def forward(x: Tensor): Tensor = {
    // 初始化隐藏状态为零
    // 形状: (num_layers, batch_size, hidden_size)
    val batchSize = x.size(0)
    val h0 = torch.zeros(Array[Long](numRnnLayers, batchSize, hiddenDim)).to(x.device, x.dtype)
    // 通过RNN层传递数据
    // rnn_out 形状: (batch_size, seq_len, hidden_size)
    // hn 形状: (num_layers, batch_size, hidden_size)
    val rnnOutput = rnn.forward(x, h0)
    val rnnOut = rnnOutput.get0
    val hn = rnnOutput.get1
    // 我们只需要最后一层、最后一个时间步的隐藏状态
    // hn 包含所有层的最终隐藏状态。
    // hn[-1] 获取最后一层的最终隐藏状态。
    // hn[-1] 的形状: (batch_size, hidden_size)
    var lastLayerHiddenState = hn.slice(0, new LongOptional(numRnnLayers - 1), new LongOptional(numRnnLayers), 1)
    lastLayerHiddenState = lastLayerHiddenState.squeeze(0)
    // 将最后一个隐藏状态通过全连接层
    // out 形状: (batch_size, output_dim)
    val out = fc.forward(lastLayerHiddenState)
    // 关闭临时张量
    h0.close()
    rnnOut.close()
    hn.close()
    lastLayerHiddenState.close()
    out
  }
}

// SimpleCNNz类实现
class SimpleCNNzs(numClasses: Long) extends Module("SimpleCNNz") {
  val padding = 1l
  val paddingPointer = new LongPointer(padding, padding)
  // 定义卷积层和池化层
  val conv1Options = new Conv2dOptions(1, 16, new LongPointer(3))
  conv1Options.stride.put(1)
  conv1Options.padding.put(paddingPointer)
  this.conv1 = register_module("conv1", new Conv2dImpl(conv1Options))
  this.relu1 = register_module("relu1", new ReLUImpl)
  val pool1Options = new MaxPool2dOptions(new LongPointer(2))
  pool1Options.stride.put(2)
  this.pool1 = register_module("pool1", new MaxPool2dImpl(pool1Options))
  val conv2Options = new Conv2dOptions(16, 32, new LongPointer(3))
  conv2Options.stride.put(1)
  conv2Options.padding.put(paddingPointer)
  this.conv2 = register_module("conv2", new Conv2dImpl(conv2Options))
  this.relu2 = register_module("relu2", new ReLUImpl)
  val pool2Options = new MaxPool2dOptions(new LongPointer(2))
  pool2Options.stride.put(2)
  this.pool2 = register_module("pool2", new MaxPool2dImpl(pool2Options))
  // 定义全连接层
  this.fc = register_module("fc", new LinearImpl(32 * 7 * 7, numClasses))
  final private var conv1: Conv2dImpl = null
  final private var relu1: ReLUImpl = null
  final private var pool1: MaxPool2dImpl = null
  final private var conv2: Conv2dImpl = null
  final private var relu2: ReLUImpl = null
  final private var pool2: MaxPool2dImpl = null
  final private var fc: LinearImpl = null

  def forward(input: Tensor): Tensor = {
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
    out
  }
}

// SimpleRNN类实现
class SimpleRNNs(inputSize: Long, private val hiddenSize: Long, outputSize: Long, private val numLayers: Long) extends Module("SimpleRNN") { // 定义RNN层
  val rnnOptions = new RNNOptions(inputSize, hiddenSize)
  rnnOptions.num_layers.put(numLayers)
  rnnOptions.batch_first.put(false) // 默认值，输入格式为: (序列长度, 批次, 输入特征)
  this.rnn = register_module("rnn", new RNNImpl(rnnOptions))
  // 定义全连接层
  this.fc = register_module("fc", new LinearImpl(hiddenSize, outputSize))
  final private var rnn: RNNImpl = null
  final private var fc: LinearImpl = null

  def forward(x: Tensor, h0: Tensor): RNNOutput = {
    // x 形状: (序列长度, 批次, 输入特征)
    // 如果未提供，则初始化隐藏状态
    if (h0 == null) h0 = torch.zeros(Array[Long](numLayers, x.size(1), hiddenSize)).to(x.device, x.dtype)
    // 数据通过RNN层
    // out 形状: (序列长度, 批次, 隐藏尺寸) -> 包含每个时间步的输出特征
    // hn 形状: (层数 * 方向数, 批次, 隐藏尺寸) -> 包含最终隐藏状态
    val rnnOutput = rnn.forward(x, h0)
    val out = rnnOutput.get0 //output
    val hn = rnnOutput.get1 //hidden state
    // 我们可以选择使用最后一个时间步的输出
    // out[-1] 形状: (批次, 隐藏尺寸)
    // 或者，如果需要，处理整个序列 'out'
    var outLastStep = out.slice(0, new LongOptional(out.size(0) - 1), new LongOptional(out.size(0)), 1)
    outLastStep = outLastStep.squeeze(0)
    // 将最后一个时间步的输出通过线性层
    val finalOutput = fc.forward(outLastStep)
    // finalOutput 形状: (批次, 输出尺寸)
    // 关闭临时张量
    if (h0 != null) h0.close()
    out.close()
    outLastStep.close()
    new RNNOutput(finalOutput, hn) // 返回最终输出和最后一个隐藏状态
  }
}

// 辅助类用于存储RNN输出和隐藏状态
class RNNOutput(private val output: Tensor, private val hiddenState: Tensor) extends AutoCloseable {
  def getOutput: Tensor = output

  def getHiddenState: Tensor = hiddenState

  override def close(): Unit = {
    output.close()
    hiddenState.close()
  }
}

object Lesson07_2 {
  def main(args: Array[String]): Unit = {
    try {
      val scope = new PointerScope
      try {
        // 06
        // 定义参数
        val inputFeatures = 10 // 例如，字符/单词的嵌入维度
        val hiddenNodes = 20
        val outputClasses = 5 // 例如，根据序列预测5个类别之一
        val sequenceLength = 15
        val batchSize = 4
        // 实例化模型
        val rnnModel = new SimpleRNNs(inputFeatures, hiddenNodes, outputClasses, 1)
        // 创建虚拟输入批次（序列长度，批次大小，输入特征）
        // requires_grad=False 用于演示
        val dummyInputRnn = torch.randn(Array[Long](sequenceLength, batchSize, inputFeatures)).to(torch.ScalarType.Float)
        dummyInputRnn.requires_grad_(false)
        // 执行前向传播（不提供h0，它将被初始化）
        val rnnOutput = rnnModel.forward(dummyInputRnn, null)
        // 打印输入和输出形状
        System.out.println("Input sequence shape: " + getShapeString(dummyInputRnn))
        System.out.println("Output prediction shape: " + getShapeString(rnnOutput.getOutput))
        System.out.println("Final hidden state shape: " + getShapeString(rnnOutput.getHiddenState))
        // 关闭临时张量
        dummyInputRnn.close()
        rnnOutput.close()
        // 05
        // 实例化模型
        val cnnModel = new SimpleCNNzs(10)
        // 创建虚拟输入批次（例如，4张图像，1通道，28x28像素）
        // requires_grad=False，因为我们只是进行前向传播演示
        val dummyInputCnn = torch.randn(Array[Long](4, 1, 28, 28)).to(torch.ScalarType.Float)
        dummyInputCnn.requires_grad_(false)
        // 执行前向传播
        val outputCnn = cnnModel.forward(dummyInputCnn)
        // 打印输入和输出形状
        System.out.println("\nInput shape: " + getShapeString(dummyInputCnn))
        System.out.println("Output shape: " + getShapeString(outputCnn))
        // 关闭临时张量
        dummyInputCnn.close()
        outputCnn.close()
        // 04
        // 示例：定义一个 LSTM 层
        val inputSize = 10
        val hiddenSize = 20
        val numLayers = 2
        // 定义LSTM层
        val lstmOptions = new LSTMOptions(inputSize, hiddenSize)
        lstmOptions.num_layers.put(numLayers)
        lstmOptions.batch_first.put(true)
        val lstmLayer = new LSTMImpl(lstmOptions)
        // 示例输入 (batch_size, seq_length, input_size)
        val batchSize02 = 5
        val seqLength = 15
        var dummyInput = torch.randn(Array[Long](batchSize02, seqLength, inputSize)).to(torch.ScalarType.Float)
        // 前向传播需要初始隐藏状态和单元状态 (h_0, c_0)
        // 如果不提供，它们默认为零。
        // 形状： (num_layers * num_directions, batch_size, hidden_size)
        val h0 = torch.randn(Array[Long](numLayers, batchSize02, hiddenSize)).to(torch.ScalarType.Float)
        val c0 = torch.randn(Array[Long](numLayers, batchSize02, hiddenSize)).to(torch.ScalarType.Float)
        // 前向传播
        val lstmOutput = lstmLayer.forward(dummyInput, new T_TensorTensor_T(h0, c0))
        // 打印结果形状
        System.out.println("\nLSTM Output shape: " + getShapeString(lstmOutput.get0))
        System.out.println("LSTM Final Hidden State shape: " + getShapeString(lstmOutput.get1.get0))
        System.out.println("LSTM Final Cell State shape: " + getShapeString(lstmOutput.get1.get1))
        // 关闭临时张量
        dummyInput.close()
        h0.close()
        c0.close()
        lstmOutput.close()
        // 05
        // 示例：定义一个 GRU 层
        val gruOptions = new GRUOptions(inputSize, hiddenSize)
        gruOptions.num_layers.put(numLayers)
        gruOptions.batch_first.put(true)
        val gruLayer = new GRUImpl(gruOptions)
        // 前向传播需要初始隐藏状态 (h_0)
        // 如果不提供，它默认为零。
        // 形状： (num_layers * num_directions, batch_size, hidden_size)
        val h0Gru = torch.randn(Array[Long](numLayers, batchSize02, hiddenSize)).to(torch.ScalarType.Float)
        // 重新创建输入张量
        dummyInput = torch.randn(Array[Long](batchSize02, seqLength, inputSize)).to(torch.ScalarType.Float)
        // 前向传播
        val gruOutput = gruLayer.forward(dummyInput, h0Gru)
        // 打印结果形状
        System.out.println("\nGRU Output shape: " + getShapeString(gruOutput.get0))
        System.out.println("GRU Final Hidden State shape: " + getShapeString(gruOutput.get1))
        // 关闭临时张量
        dummyInput.close()
        h0Gru.close()
        gruOutput.close()
        // 调用mains方法演示其他功能
        mains()
      } catch {
        case e: Exception =>
          e.printStackTrace()
      } finally if (scope != null) scope.close()
    }
  }

  def mains(): Unit = {
    try {
      val scope = new PointerScope
      try {
        // 03
        // 示例参数
        val seqLen = 20 // 最长序列长度
        val batchSize = 32 // 批次中的序列数量
        val inputFeatures = 100 // 每个词嵌入的维度
        val hiddenSize = 50 // RNN的示例隐藏大小
        // 创建一个批次维度在前的虚拟输入张量
        // 形状: (批次大小, 序列长度, 输入特征)
        val rnnInputBatchFirst = torch.randn(Array[Long](batchSize, seqLen, inputFeatures)).to(torch.ScalarType.Float)
        // 使用 batch_first=True 初始化RNN层
        val rnnOptions = new RNNOptions(inputFeatures, hiddenSize)
        rnnOptions.batch_first.put(true)
        val rnnLayer = new RNNImpl(rnnOptions)
        // 将输入通过层（输出形状也将是批次维度在前）
        val rnnOutput = rnnLayer.forward(rnnInputBatchFirst, null)
        System.out.println("\n批次维度优先的RNN输入形状: " + getShapeString(rnnInputBatchFirst))
        System.out.println("批次维度优先的RNN输出形状: " + getShapeString(rnnOutput.get0))
        // 关闭临时张量
        rnnInputBatchFirst.close()
        rnnOutput.close()
        // 02
        // 示例参数
        val seqLen2 = 20 // 最长序列长度
        val batchSize2 = 32 // 批次中的序列数量
        val inputFeatures2 = 100 // 每个词嵌入的维度
        // 创建一个虚拟输入张量（例如，用随机数填充）
        // 形状: (序列长度, 批次大小, 输入特征)
        val rnnInput = torch.randn(Array[Long](seqLen2, batchSize2, inputFeatures2))
        System.out.println("\n标准RNN输入形状: " + getShapeString(rnnInput))
        // 关闭临时张量
        rnnInput.close()
        // 01
        // --- 示例用法 ---
        // 定义模型参数
        val INPUT_DIM = 10 // 输入特征维度（例如，嵌入大小）
        val HIDDEN_DIM = 20 // 隐藏状态维度
        val OUTPUT_DIM = 5 // 输出维度（例如，类别数量）
        val NUM_LAYERS = 1 // RNN层数
        // 创建模型
        val model = new SimpleRNNModel(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, NUM_LAYERS)
        System.out.print("\n模型结构: ")
        System.out.print(model)
        // 创建一些虚拟输入数据
        val BATCH_SIZE = 4
        val SEQ_LEN = 15
        val dummyInput = torch.randn(Array[Long](BATCH_SIZE, SEQ_LEN, INPUT_DIM)).to(torch.ScalarType.Float) // 形状: (batch, seq, feature)
        // 执行前向传播
        val output02 = model.forward(dummyInput)
        // 打印输入和输出形状
        System.out.print("\n输入形状: " + getShapeString(dummyInput))
        System.out.print(" 输出形状: " + getShapeString(output02))
        // 关闭临时张量
        dummyInput.close()
        output02.close()
      } catch {
        case e: Exception =>
          e.printStackTrace()
      } finally if (scope != null) scope.close()
    }
  }

  // 辅助方法：获取张量形状的字符串表示
  private def getShapeString(tensor: Tensor) = {
    val sizes = tensor.sizes
    val sb = new lang.StringBuilder("(")
    for (i <- 0 until sizes.length) {
      if (i > 0) sb.append(", ")
      sb.append(sizes(i))
    }
    sb.append(")")
    sb.toString
  }
}