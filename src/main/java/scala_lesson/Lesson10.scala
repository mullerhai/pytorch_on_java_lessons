package scala_lesson

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.javacpp.indexer.LongIndexer
import org.bytedeco.pytorch.{Module, *}
import org.bytedeco.pytorch.global.torch

import java.util

object Lesson10 {
  // 位置前馈网络
  class PositionWiseFeedForward(d_model: Long, d_ff: Long, dropout_p: Double) extends Module("PositionWiseFeedForward") {
    this.linear1 = register_module("linear1", new LinearImpl(d_model, d_ff))
    this.activation = register_module("activation", new GELUImpl)
    this.dropout = register_module("dropout", new DropoutImpl(dropout_p))
    this.linear2 = register_module("linear2", new LinearImpl(d_ff, d_model))
    final private var linear1: LinearImpl = null
    final private var activation: GELUImpl = null
    final private var dropout: DropoutImpl = null
    final private var linear2: LinearImpl = null

    def forward(input: Tensor): Tensor = {
      var x = linear1.forward(input)
      x = activation.forward(x)
      x = dropout.forward(x)
      x = linear2.forward(x)
      x
    }
  }

  // 编码器层
  class EncoderLayer(d_model: Long, num_heads: Long, d_ff: Long, dropout: Double) extends Module("EncoderLayer") {
    this.self_attn = new Lesson10.MultiHeadAttention(d_model, num_heads, dropout)
    this.add_norm1 = new Lesson10.AddNorm(d_model, dropout)
    this.ffn = new Lesson10.PositionWiseFeedForward(d_model, d_ff, dropout)
    this.add_norm2 = new Lesson10.AddNorm(d_model, dropout)
    final private var self_attn: Lesson10.MultiHeadAttention = null
    final private var add_norm1: Lesson10.AddNorm = null
    final private var ffn: Lesson10.PositionWiseFeedForward = null
    final private var add_norm2: Lesson10.AddNorm = null

    def forward(input: Tensor, mask: Tensor): Tensor = {
      val attn_output = self_attn.forward(input, input, input, mask)
      var x = add_norm1.forward(input, attn_output)
      val ffn_output = ffn.forward(x)
      x = add_norm2.forward(x, ffn_output)
      x
    }
  }

  // 解码器层
  class DecoderLayer(d_model: Long, num_heads: Long, d_ff: Long, dropout: Double) extends Module("DecoderLayer") {
    this.masked_self_attn = new Lesson10.MultiHeadAttention(d_model, num_heads, dropout)
    this.add_norm1 = new Lesson10.AddNorm(d_model, dropout)
    this.encoder_decoder_attn = new Lesson10.MultiHeadAttention(d_model, num_heads, dropout)
    this.add_norm2 = new Lesson10.AddNorm(d_model, dropout)
    this.ffn = new Lesson10.PositionWiseFeedForward(d_model, d_ff, dropout)
    this.add_norm3 = new Lesson10.AddNorm(d_model, dropout)
    final private var masked_self_attn: Lesson10.MultiHeadAttention = null
    final private var add_norm1: Lesson10.AddNorm = null
    final private var encoder_decoder_attn: Lesson10.MultiHeadAttention = null
    final private var add_norm2: Lesson10.AddNorm = null
    final private var ffn: Lesson10.PositionWiseFeedForward = null
    final private var add_norm3: Lesson10.AddNorm = null

    def forward(input: Tensor, encoder_output: Tensor, look_ahead_mask: Tensor, padding_mask: Tensor): Tensor = {
      val self_attn_output = masked_self_attn.forward(input, input, input, look_ahead_mask)
      var x = add_norm1.forward(input, self_attn_output)
      val enc_dec_attn_output = encoder_decoder_attn.forward(x, encoder_output, encoder_output, padding_mask)
      x = add_norm2.forward(x, enc_dec_attn_output)
      val ffn_output = ffn.forward(x)
      x = add_norm3.forward(x, ffn_output)
      x
    }
  }

  // 残差连接和层归一化
  class AddNorm(normalized_shape: Long, dropout: Double) extends Module("AddNorm") {
    this.layer_norm = register_module("layer_norm", new LayerNormImpl(Array[Long](normalized_shape)))
    this.dropoutLayer = register_module("dropout", new DropoutImpl(dropout))
    final private var layer_norm: LayerNormImpl = null
    final private var dropoutLayer: DropoutImpl = null

    def forward(input: Tensor, sublayer_output: Tensor): Tensor = layer_norm.forward(input.add(dropoutLayer.forward(sublayer_output)))
  }

  // 多头注意力
  class MultiHeadAttention(private val d_model: Long, private val num_heads: Long, dropout: Double) extends Module("MultiHeadAttention") {
    this.d_k = d_model / num_heads
    this.W_q = register_module("W_q", new LinearImpl(d_model, d_model))
    this.W_k = register_module("W_k", new LinearImpl(d_model, d_model))
    this.W_v = register_module("W_v", new LinearImpl(d_model, d_model))
    this.W_o = register_module("W_o", new LinearImpl(d_model, d_model))
    this.dropout = register_module("dropout", new DropoutImpl(dropout))
    final private var W_q: LinearImpl = null
    final private var W_k: LinearImpl = null
    final private var W_v: LinearImpl = null
    final private var W_o: LinearImpl = null
    final private var dropout: DropoutImpl = null
    final private var d_k = 0L

    private def split_heads(input: Tensor) = {
      val batch_size = input.size(0)
      val seq_len = input.size(1)
      // 重塑为 (batch_size, seq_len, num_heads, d_k)
      val x = input.view(batch_size, seq_len, num_heads, d_k)
      // 转置为 (batch_size, num_heads, seq_len, d_k)
      x.transpose(1, 2)
    }

    private def combine_heads(input: Tensor) = {
      val batch_size = input.size(0)
      val seq_len = input.size(2)
      // 转置回 (batch_size, seq_len, num_heads, d_k)
      val x = input.transpose(1, 2).contiguous
      // 重塑为 (batch_size, seq_len, d_model)
      x.view(batch_size, seq_len, d_model)
    }

    def forward(q: Tensor, k: Tensor, v: Tensor, mask: Tensor): Tensor = {
      // 应用线性投影
      var new_q = W_q.forward(q)
      var new_k = W_k.forward(k)
      var new_v = W_v.forward(v)
      // 分割成多个头
      new_q = split_heads(new_q)
      new_k = split_heads(new_k)
      new_v = split_heads(new_v)
      // 应用缩放点积注意力
      val result = scaled_dot_product_attention(new_q, new_k, new_v, mask)
      val attention_output = result.output
      // 合并头
      var output = combine_heads(attention_output)
      // 最终线性层
      output = W_o.forward(output)
      output
    }
  }

  // 缩放点积注意力结果
  class ScaledDotProductResult(val output: Tensor, val attn_weights: Tensor) extends AutoCloseable {
    override def close(): Unit = {
      output.close()
      attn_weights.close()
    }
  }

  // 缩放点积注意力
  private def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) = {
    val d_k = q.size(-1)
    // Q与K转置的矩阵乘法
    val score = torch.matmul(q, k.transpose(-2, -1)).div(torch.sqrt(torch.tensor(d_k, torch.ScalarType.Float)))
    var scores = score.to(torch.ScalarType.Float)
    // 应用掩码
    if (mask != null) scores = scores.masked_fill(mask.eq(0), -1e9)
    // 应用softmax获取注意力权重
    val attn_weights = torch.softmax(scores, -1)
    // 权重与V的矩阵乘法
    val output = torch.matmul(attn_weights, v)
    new Lesson10.ScaledDotProductResult(output.to(torch.ScalarType.Float), attn_weights)
  }

  // 位置编码
  class PositionalEncoding(d_model: Long, dropout: Double, max_len: Long) extends Module("PositionalEncoding") {
    this.dropoutLayer = register_module("dropout", new DropoutImpl(dropout))
    // 创建位置索引
    val position: Tensor = torch.arange(max_len).unsqueeze(1)
    // 计算正弦和余弦参数的除数项
    val div_term: Tensor = torch.exp(torch.arange(0, d_model, 2).mul(-Math.log(10000.0) / d_model))
    // 初始化位置编码矩阵
    var pe: Tensor = torch.zeros(max_len, d_model)
    val sinPos: Tensor = torch.sin(position.mul(div_term))
    val cosPos: Tensor = torch.cos(position.mul(div_term))
    // 对偶数索引应用sin，对奇数索引应用cos
    pe.index_put_(new LongIndexer(Array[Long](0, 0)).slice(0, 0, max_len).slice(1, 0, d_model, 2), sinPos)
    pe.index_put_(new LongIndexer(Array[Long](0, 0)).slice(0, 0, max_len).slice(1, 1, d_model, 2), cosPos)
    // 添加批次维度并注册为缓冲区
    pe = pe.unsqueeze(0)
    this.pe = pe
    register_buffer("pe", this.pe)
    final private var dropoutLayer: DropoutImpl = null
    final private var pe: Tensor = null

    def forward(input: Tensor): Tensor = {
      // 将位置编码添加到输入嵌入
      val seq_len = input.size(1)
      val x = input.add(pe.slice(1, 0, seq_len))
      dropoutLayer.forward(x)
    }
  }

  // Transformer模型
  class Transformer(num_encoder_layers: Long, num_decoder_layers: Long, private val d_model: Long, num_heads: Long, d_ff: Long, input_vocab_size: Long, target_vocab_size: Long, max_seq_len: Long, dropout_p: Double) extends Module("Transformer") {
    this.encoder_embedding = register_module("encoder_embedding", new EmbeddingImpl(input_vocab_size, d_model))
    this.decoder_embedding = register_module("decoder_embedding", new EmbeddingImpl(target_vocab_size, d_model))
    this.positional_encoding = new Lesson10.PositionalEncoding(d_model, dropout_p, max_seq_len)
    // 创建编码器层列表
    this.encoder_layers = new util.ArrayList[Lesson10.EncoderLayer]
    var i = 0
    while (i < num_encoder_layers) {
      val layer = new Lesson10.EncoderLayer(d_model, num_heads, d_ff, dropout_p)
      encoder_layers.add(layer)
      register_module("encoder_layer_" + i, layer)
      i += 1
    }
    // 创建解码器层列表
    this.decoder_layers = new util.ArrayList[Lesson10.DecoderLayer]
    var i = 0
    while (i < num_decoder_layers) {
      val layer = new Lesson10.DecoderLayer(d_model, num_heads, d_ff, dropout_p)
      decoder_layers.add(layer)
      register_module("decoder_layer_" + i, layer)
      i += 1
    }
    this.final_linear = register_module("final_linear", new LinearImpl(d_model, target_vocab_size))
    this.dropout = register_module("dropout", new DropoutImpl(dropout_p))
    final private var encoder_embedding: EmbeddingImpl = null
    final private var decoder_embedding: EmbeddingImpl = null
    final private var positional_encoding: Lesson10.PositionalEncoding = null
    final private var encoder_layers: util.List[Lesson10.EncoderLayer] = null
    final private var decoder_layers: util.List[Lesson10.DecoderLayer] = null
    final private var final_linear: LinearImpl = null
    final private var dropout: DropoutImpl = null

    private def create_padding_mask(seq: Tensor, pad_token_idx: Long) = {
      // 输出掩码形状: (batch_size, 1, 1, seq_len)
      seq.ne(pad_token_idx).unsqueeze(1).unsqueeze(2)
    }

    private def create_look_ahead_mask(size: Long) = {
      // 创建上三角矩阵用于掩盖未来词元
      val mask = torch.triu(torch.ones(Array[Long](size, size)), 1).to(torch.torch_bool)
      // 扩展维度: (1, 1, size, size)
      mask.unsqueeze(0).unsqueeze(0)
    }

    private def encode(src: Tensor, src_mask: Tensor) = {
      // 源: (batch_size, src_seq_len)
      // 源掩码: (batch_size, 1, 1, src_seq_len)
      val src_emb = encoder_embedding.forward(src).mul(torch.sqrt(torch.tensor(d_model, torch.torch_float32)))
      val src_pos_emb = positional_encoding.forward(src_emb)
      var enc_output = dropout.forward(src_pos_emb)
      import scala.collection.JavaConversions.*
      for (layer <- encoder_layers) {
        enc_output = layer.forward(enc_output, src_mask)
      }
      enc_output
    }

    private def decode(tgt: Tensor, encoder_output: Tensor, look_ahead_mask: Tensor, padding_mask: Tensor) = {
      // 目标: (batch_size, tgt_seq_len)
      val tgt_emb = decoder_embedding.forward(tgt).mul(torch.sqrt(torch.tensor(d_model, torch.torch_float32)))
      val tgt_pos_emb = positional_encoding.forward(tgt_emb)
      var dec_output = dropout.forward(tgt_pos_emb)
      import scala.collection.JavaConversions.*
      for (layer <- decoder_layers) {
        dec_output = layer.forward(dec_output, encoder_output, look_ahead_mask, padding_mask)
      }
      dec_output
    }

    def forward(src: Tensor, tgt: Tensor): Tensor = {
      // 源: (batch_size, src_seq_len)
      // 目标: (batch_size, tgt_seq_len)
      val src_padding_mask = create_padding_mask(src, 0)
      val tgt_padding_mask = create_padding_mask(tgt, 0)
      val look_ahead_mask = create_look_ahead_mask(tgt.size(1)).to(tgt.device)
      // 结合前瞻掩码和目标填充掩码
      val combined_look_ahead_mask = torch.logical_and(tgt_padding_mask.transpose(-2, -1), look_ahead_mask)
      val encoder_output = encode(src, src_padding_mask)
      val decoder_output = decode(tgt, encoder_output, combined_look_ahead_mask, src_padding_mask)
      // 最终线性投影
      val output = final_linear.forward(decoder_output)
      output
    }
  }

  def main(args: Array[String]): Unit = {
    try {
      val scope = new PointerScope
      try {
        // 01 - 嵌入层示例
        val vocab_size = 10000
        val d_model = 512
        val embedding = new EmbeddingImpl(vocab_size, d_model)
        // 示例用法：2个序列的批次，长度为10
        val input_tokens = torch.randint(0, vocab_size, Array[Long](2, 10))
        val input_embeddings = embedding.forward(input_tokens)
        System.out.println("输入形状: " + getShapeString(input_tokens))
        System.out.println("嵌入形状: " + getShapeString(input_embeddings))
        // 02 - 位置编码示例
        val pos_encoder = new Lesson10.PositionalEncoding(d_model, 0.1, 5000)
        val final_input = pos_encoder.forward(input_embeddings.mul(torch.sqrt(torch.tensor(d_model, torch.torch_float32))))
        System.out.println("位置编码后的形状: " + getShapeString(final_input))
        // 03 - 多头注意力示例
        val mha = new Lesson10.MultiHeadAttention(d_model, 8, 0.1)
        val query = final_input
        val key = final_input
        val value = final_input
        val attention_result = mha.forward(query, key, value, null)
        System.out.println("多头注意力输出形状: " + getShapeString(attention_result))
        // 04 - 加和归一化示例
        val dropout_rate = 0.1
        val add_norm1 = new Lesson10.AddNorm(d_model, dropout_rate)
        val normed_attention_output = add_norm1.forward(final_input, attention_result)
        System.out.println("加和归一化输出形状: " + getShapeString(normed_attention_output))
        // 05 - 位置前馈网络示例
        val d_ff = d_model * 4
        val ffn = new Lesson10.PositionWiseFeedForward(d_model, d_ff, dropout_rate)
        val ffn_output = ffn.forward(normed_attention_output)
        // 应用第二个加和归一化层
        val add_norm2 = new Lesson10.AddNorm(d_model, dropout_rate)
        val encoder_layer_output = add_norm2.forward(normed_attention_output, ffn_output)
        System.out.println("FFN输出形状: " + getShapeString(ffn_output))
        System.out.println("编码器层输出形状: " + getShapeString(encoder_layer_output))
        // 06 - Transformer模型示例
        val transformer_model = new Lesson10.Transformer(6, 6, d_model, 8, 2048, vocab_size, 12000, 500, 0.1)
        // 用于形状检查的虚拟输入
        val src_dummy = torch.randint(1, vocab_size, Array[Long](2, 100))
        val tgt_dummy = torch.randint(1, 12000, Array[Long](2, 120))
        // 前向传播
        val output_logits = transformer_model.forward(src_dummy, tgt_dummy)
        System.out.println("最终输出形状 (logits): " + getShapeString(output_logits))
        // 清理资源
        input_tokens.close()
        input_embeddings.close()
        final_input.close()
        attention_result.close()
        normed_attention_output.close()
        ffn_output.close()
        encoder_layer_output.close()
        src_dummy.close()
        tgt_dummy.close()
        output_logits.close()
        embedding.close()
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