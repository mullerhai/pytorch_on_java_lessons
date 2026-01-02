package kotlin_lesson

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.javacpp.indexer.LongIndexer
import org.bytedeco.pytorch.DropoutImpl
import org.bytedeco.pytorch.EmbeddingImpl
import org.bytedeco.pytorch.GELUImpl
import org.bytedeco.pytorch.LayerNormImpl
import org.bytedeco.pytorch.LinearImpl
import org.bytedeco.pytorch.Module
import org.bytedeco.pytorch.Tensor
import org.bytedeco.pytorch.global.torch

object Lesson10 {
    // 位置前馈网络
    class PositionWiseFeedForward(d_model: Long, d_ff: Long, dropout_p: Double) : Module("PositionWiseFeedForward") {
        private val linear1: LinearImpl
        private val activation: GELUImpl
        private val dropout: DropoutImpl
        private val linear2: LinearImpl

        init {
            linear1 = register_module("linear1", LinearImpl(d_model, d_ff))
            activation = register_module("activation", GELUImpl())
            dropout = register_module("dropout", DropoutImpl(dropout_p))
            linear2 = register_module("linear2", LinearImpl(d_ff, d_model))
        }

        fun forward(input: Tensor): Tensor {
            var x = linear1.forward(input)
            x = activation.forward(x)
            x = dropout.forward(x)
            x = linear2.forward(x)
            return x
        }
    }

    // 编码器层
    class EncoderLayer(d_model: Long, num_heads: Long, d_ff: Long, dropout: Double) : Module("EncoderLayer") {
        private val self_attn: MultiHeadAttention
        private val add_norm1: AddNorm
        private val ffn: PositionWiseFeedForward
        private val add_norm2: AddNorm

        init {
            self_attn = MultiHeadAttention(d_model, num_heads, dropout)
            add_norm1 = AddNorm(d_model, dropout)
            ffn = PositionWiseFeedForward(d_model, d_ff, dropout)
            add_norm2 = AddNorm(d_model, dropout)
        }

        fun forward(input: Tensor, mask: Tensor): Tensor {
            val attn_output = self_attn.forward(input, input, input, mask)
            var x = add_norm1.forward(input, attn_output)
            val ffn_output = ffn.forward(x)
            x = add_norm2.forward(x, ffn_output)
            return x
        }
    }

    // 解码器层
    class DecoderLayer(d_model: Long, num_heads: Long, d_ff: Long, dropout: Double) : Module("DecoderLayer") {
        private val masked_self_attn: MultiHeadAttention
        private val add_norm1: AddNorm
        private val encoder_decoder_attn: MultiHeadAttention
        private val add_norm2: AddNorm
        private val ffn: PositionWiseFeedForward
        private val add_norm3: AddNorm

        init {
            masked_self_attn = MultiHeadAttention(d_model, num_heads, dropout)
            add_norm1 = AddNorm(d_model, dropout)
            encoder_decoder_attn = MultiHeadAttention(d_model, num_heads, dropout)
            add_norm2 = AddNorm(d_model, dropout)
            ffn = PositionWiseFeedForward(d_model, d_ff, dropout)
            add_norm3 = AddNorm(d_model, dropout)
        }

        fun forward(input: Tensor, encoder_output: Tensor, look_ahead_mask: Tensor, padding_mask: Tensor): Tensor {
            val self_attn_output = masked_self_attn.forward(input, input, input, look_ahead_mask)
            var x = add_norm1.forward(input, self_attn_output)
            val enc_dec_attn_output = encoder_decoder_attn.forward(x, encoder_output, encoder_output, padding_mask)
            x = add_norm2.forward(x, enc_dec_attn_output)
            val ffn_output = ffn.forward(x)
            x = add_norm3.forward(x, ffn_output)
            return x
        }
    }

    // 残差连接和层归一化
    class AddNorm(normalized_shape: Long, dropout: Double) : Module("AddNorm") {
        private val layer_norm: LayerNormImpl
        private val dropoutLayer: DropoutImpl

        init {
            layer_norm = register_module("layer_norm", LayerNormImpl(longArrayOf(normalized_shape)))
            dropoutLayer = register_module("dropout", DropoutImpl(dropout))
        }

        fun forward(input: Tensor, sublayer_output: Tensor): Tensor {
            return layer_norm.forward(input.add(dropoutLayer.forward(sublayer_output)))
        }
    }

    // 多头注意力
    class MultiHeadAttention(d_model: Long, num_heads: Long, dropout: Double) : Module("MultiHeadAttention") {
        private val W_q: LinearImpl
        private val W_k: LinearImpl
        private val W_v: LinearImpl
        private val W_o: LinearImpl
        private val dropout: DropoutImpl
        private val d_model: Long
        private val num_heads: Long
        private val d_k: Long

        init {
            this.d_model = d_model
            this.num_heads = num_heads
            this.d_k = d_model / num_heads

            W_q = register_module("W_q", LinearImpl(d_model, d_model))
            W_k = register_module("W_k", LinearImpl(d_model, d_model))
            W_v = register_module("W_v", LinearImpl(d_model, d_model))
            W_o = register_module("W_o", LinearImpl(d_model, d_model))
            this.dropout = register_module("dropout", DropoutImpl(dropout))
        }

        private fun split_heads(input: Tensor): Tensor {
            val batch_size = input.size(0)
            val seq_len = input.size(1)
            // 重塑为 (batch_size, seq_len, num_heads, d_k)
            var x = input.view(batch_size, seq_len, num_heads, d_k)
            // 转置为 (batch_size, num_heads, seq_len, d_k)
            return x.transpose(1, 2)
        }

        private fun combine_heads(input: Tensor): Tensor {
            val batch_size = input.size(0)
            val seq_len = input.size(2)
            // 转置回 (batch_size, seq_len, num_heads, d_k)
            var x = input.transpose(1, 2).contiguous()
            // 重塑为 (batch_size, seq_len, d_model)
            return x.view(batch_size, seq_len, d_model)
        }

        fun forward(q: Tensor, k: Tensor, v: Tensor, mask: Tensor?): Tensor {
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

            return output
        }
    }

    // 缩放点积注意力结果
    class ScaledDotProductResult(private val output: Tensor, private val attn_weights: Tensor) : AutoCloseable {
        override fun close() {
            output.close()
            attn_weights.close()
        }
    }

    // 缩放点积注意力
    private fun scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor?): ScaledDotProductResult {
        val d_k = q.size(-1)
        // Q与K转置的矩阵乘法
        var score = torch.matmul(q, k.transpose(-2, -1)).div(torch.sqrt(torch.tensor(d_k, torch.ScalarType.Float)))

        var scores = score.to(torch.ScalarType.Float)
        // 应用掩码
        if (mask != null) {
            scores = scores.masked_fill(mask.eq(0), -1e9)
        }

        // 应用softmax获取注意力权重
        val attn_weights = torch.softmax(scores, -1)
        // 权重与V的矩阵乘法
        val output = torch.matmul(attn_weights, v)

        return ScaledDotProductResult(output.to(torch.ScalarType.Float), attn_weights)
    }

    // 位置编码
    class PositionalEncoding(d_model: Long, dropout: Double, max_len: Long) : Module("PositionalEncoding") {
        private val dropoutLayer: DropoutImpl
        private val pe: Tensor

        init {
            dropoutLayer = register_module("dropout", DropoutImpl(dropout))

            // 创建位置索引
            val position = torch.arange(max_len).unsqueeze(1)

            // 计算正弦和余弦参数的除数项
            val div_term = torch.exp(
                torch.arange(0, d_model, 2).mul(-Math.log(10000.0) / d_model)
            )

            // 初始化位置编码矩阵
            val pe = torch.zeros(max_len, d_model)
            val sinPos = torch.sin(position.mul(div_term))
            val cosPos = torch.cos(position.mul(div_term))

            // 对偶数索引应用sin，对奇数索引应用cos
            pe.index_put(LongIndexer.create(longArrayOf(0, 0)).slice(0, 0, max_len).slice(1, 0, d_model, 2), sinPos)
            pe.index_put(LongIndexer.create(longArrayOf(0, 0)).slice(0, 0, max_len).slice(1, 1, d_model, 2), cosPos)

            // 添加批次维度并注册为缓冲区
            val peWithBatch = pe.unsqueeze(0)
            this.pe = peWithBatch
            register_buffer("pe", this.pe)
        }

        fun forward(input: Tensor): Tensor {
            // 将位置编码添加到输入嵌入
            val seq_len = input.size(1)
            val x = input.add(pe.slice(1, 0, seq_len))
            return dropoutLayer.forward(x)
        }
    }

    // Transformer模型
    class Transformer(
        num_encoder_layers: Long,
        num_decoder_layers: Long,
        d_model: Long,
        num_heads: Long,
        d_ff: Long,
        input_vocab_size: Long,
        target_vocab_size: Long,
        max_seq_len: Long,
        dropout_p: Double
    ) : Module("Transformer") {
        private val encoder_embedding: EmbeddingImpl
        private val decoder_embedding: EmbeddingImpl
        private val positional_encoding: PositionalEncoding
        private val encoder_layers: MutableList<EncoderLayer>
        private val decoder_layers: MutableList<DecoderLayer>
        private val final_linear: LinearImpl
        private val dropout: DropoutImpl
        private val d_model: Long

        init {
            this.d_model = d_model

            encoder_embedding = register_module("encoder_embedding", EmbeddingImpl(input_vocab_size, d_model))
            decoder_embedding = register_module("decoder_embedding", EmbeddingImpl(target_vocab_size, d_model))
            positional_encoding = PositionalEncoding(d_model, dropout_p, max_seq_len)

            // 创建编码器层列表
            encoder_layers = mutableListOf()
            for (i in 0 until num_encoder_layers) {
                val layer = EncoderLayer(d_model, num_heads, d_ff, dropout_p)
                encoder_layers.add(layer)
                register_module("encoder_layer_$i", layer)
            }

            // 创建解码器层列表
            decoder_layers = mutableListOf()
            for (i in 0 until num_decoder_layers) {
                val layer = DecoderLayer(d_model, num_heads, d_ff, dropout_p)
                decoder_layers.add(layer)
                register_module("decoder_layer_$i", layer)
            }

            final_linear = register_module("final_linear", LinearImpl(d_model, target_vocab_size))
            dropout = register_module("dropout", DropoutImpl(dropout_p))
        }

        private fun create_padding_mask(seq: Tensor, pad_token_idx: Long): Tensor {
            // 输出掩码形状: (batch_size, 1, 1, seq_len)
            return seq.ne(pad_token_idx).unsqueeze(1).unsqueeze(2)
        }

        private fun create_look_ahead_mask(size: Long): Tensor {
            // 创建上三角矩阵用于掩盖未来词元
            val mask = torch.triu(torch.ones(longArrayOf(size, size)), 1).to(torch.torch_bool)
            // 扩展维度: (1, 1, size, size)
            return mask.unsqueeze(0).unsqueeze(0)
        }

        private fun encode(src: Tensor, src_mask: Tensor): Tensor {
            // 源: (batch_size, src_seq_len)
            // 源掩码: (batch_size, 1, 1, src_seq_len)
            var src_emb = encoder_embedding.forward(src).mul(torch.sqrt(torch.tensor(d_model, torch.torch_float32())))
            var src_pos_emb = positional_encoding.forward(src_emb)
            var enc_output = dropout.forward(src_pos_emb)

            for (layer in encoder_layers) {
                enc_output = layer.forward(enc_output, src_mask)
            }

            return enc_output
        }

        private fun decode(tgt: Tensor, encoder_output: Tensor, look_ahead_mask: Tensor, padding_mask: Tensor): Tensor {
            // 目标: (batch_size, tgt_seq_len)
            var tgt_emb = decoder_embedding.forward(tgt).mul(torch.sqrt(torch.tensor(d_model, torch.torch_float32())))
            var tgt_pos_emb = positional_encoding.forward(tgt_emb)
            var dec_output = dropout.forward(tgt_pos_emb)

            for (layer in decoder_layers) {
                dec_output = layer.forward(dec_output, encoder_output, look_ahead_mask, padding_mask)
            }

            return dec_output
        }

        fun forward(src: Tensor, tgt: Tensor): Tensor {
            // 源: (batch_size, src_seq_len)
            // 目标: (batch_size, tgt_seq_len)
            val src_padding_mask = create_padding_mask(src, 0)
            val tgt_padding_mask = create_padding_mask(tgt, 0)
            val look_ahead_mask = create_look_ahead_mask(tgt.size(1)).to(tgt.device())

            // 结合前瞻掩码和目标填充掩码
            val combined_look_ahead_mask = torch.logical_and(
                tgt_padding_mask.transpose(-2, -1),
                look_ahead_mask
            )

            val encoder_output = encode(src, src_padding_mask)
            val decoder_output = decode(tgt, encoder_output, combined_look_ahead_mask, src_padding_mask)

            // 最终线性投影
            val output = final_linear.forward(decoder_output)

            return output
        }
    }

    @JvmStatic
    fun main(args: Array<String>) {
        PointerScope().use {
            // 01 - 嵌入层示例
            val vocab_size = 10000L
            val d_model = 512L

            val embedding = EmbeddingImpl(vocab_size, d_model)

            // 示例用法：2个序列的批次，长度为10
            val input_tokens = torch.randint(0, vocab_size, longArrayOf(2, 10))
            val input_embeddings = embedding.forward(input_tokens)

            println("输入形状: " + getShapeString(input_tokens))
            println("嵌入形状: " + getShapeString(input_embeddings))

            // 02 - 位置编码示例
            val pos_encoder = PositionalEncoding(d_model, 0.1, 5000)
            val final_input = pos_encoder.forward(input_embeddings.mul(torch.sqrt(torch.tensor(d_model, torch.torch_float32()))))

            println("位置编码后的形状: " + getShapeString(final_input))

            // 03 - 多头注意力示例
            val mha = MultiHeadAttention(d_model, 8, 0.1)
            val query = final_input
            val key = final_input
            val value = final_input

            val attention_result = mha.forward(query, key, value, null)

            println("多头注意力输出形状: " + getShapeString(attention_result))

            // 04 - 加和归一化示例
            val dropout_rate = 0.1
            val add_norm1 = AddNorm(d_model, dropout_rate)
            val normed_attention_output = add_norm1.forward(final_input, attention_result)

            println("加和归一化输出形状: " + getShapeString(normed_attention_output))

            // 05 - 位置前馈网络示例
            val d_ff = d_model * 4
            val ffn = PositionWiseFeedForward(d_model, d_ff, dropout_rate)
            val ffn_output = ffn.forward(normed_attention_output)

            // 应用第二个加和归一化层
            val add_norm2 = AddNorm(d_model, dropout_rate)
            val encoder_layer_output = add_norm2.forward(normed_attention_output, ffn_output)

            println("FFN输出形状: " + getShapeString(ffn_output))
            println("编码器层输出形状: " + getShapeString(encoder_layer_output))

            // 06 - Transformer模型示例
            val transformer_model = Transformer(
                6, 6, d_model, 8, 2048, vocab_size, 12000, 500, 0.1
            )

            // 用于形状检查的虚拟输入
            val src_dummy = torch.randint(1, vocab_size, longArrayOf(2, 100))
            val tgt_dummy = torch.randint(1, 12000, longArrayOf(2, 120))

            // 前向传播
            val output_logits = transformer_model.forward(src_dummy, tgt_dummy)
            println("最终输出形状 (logits): " + getShapeString(output_logits))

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
        }
    }

    // 辅助方法：获取张量形状的字符串表示
    private fun getShapeString(tensor: Tensor): String {
        val sizes = tensor.sizes()
        val sb = StringBuilder("(")
        for (i in sizes.indices) {
            if (i > 0) sb.append(", ")
            sb.append(sizes[i])
        }
        sb.append(")")
        return sb.toString()
    }
}