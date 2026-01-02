package kotlin_lesson

import org.bytedeco.javacpp.DoublePointer
import org.bytedeco.javacpp.LongPointer
import org.bytedeco.pytorch.BoolOptional
import org.bytedeco.pytorch.DeviceOptional
import org.bytedeco.pytorch.Scalar
import org.bytedeco.pytorch.TensorArrayRefOptional
import org.bytedeco.pytorch.TensorOptions
import org.bytedeco.pytorch.global.torch

object Lesson03 {
    @JvmStatic
    fun main(args: Array<String>) {
        // 01. 基本梯度跟踪
        val x = torch.tensor(DoublePointer(2.0), torch.requires_grad(true))
        val w = torch.tensor(DoublePointer(3.0), torch.requires_grad(true))
        val b = torch.tensor(DoublePointer(1.0), torch.requires_grad(true))
        
        val y = w.mul(x)  // 中间结果 'y'
        val z = y.add(b)  // 最终结果 'z'
        System.out.printf("Result z: %s%n", z)
        
        // 02. 默认requires_grad行为
        val x2 = torch.tensor(DoublePointer(1.0, 2.0, 3.0))
        System.out.printf("\nTensor x: %s%n", x2)
        System.out.printf("x.requires_grad: %b%n", x2.requires_grad())
        
        val y2 = torch.tensor(DoublePointer(4.0, 5.0, 6.0), torch.requires_grad(false))
        System.out.printf("\nTensor y: %s%n", y2)
        System.out.printf("y.requires_grad: %b%n", y2.requires_grad())
        
        // 03. 创建时启用梯度追踪
        val w2 = torch.tensor(DoublePointer(0.5, -1.0), torch.requires_grad(true))
        System.out.printf("\nTensor w: %s%n", w2)
        System.out.printf("w2.requires_grad: %b%n", w2.requires_grad())
        
        // 04. 创建后启用梯度追踪
        val b2 = torch.tensor(DoublePointer(0.1))
        System.out.printf("\nTensor b (before): %s%n", b)
        System.out.printf("b2.requires_grad (before): %b%n", b2.requires_grad())
        
        // 在创建后启用梯度追踪
        b2.requires_grad_(true)
        System.out.printf("\nTensor b (after): %s%n", b2)
        System.out.printf("b2.requires_grad (after): %b%n", b2.requires_grad())
        
        // 05. 尝试对整数张量设置requires_grad
        try {
            val tensorOptions2 = TensorOptions()
                .layout(LayoutOptional(Layout.Strided))
                .dtype(ScalarTypeOptional(ScalarType.Long))
                .device(DeviceOptional(Device(DeviceType.CPU)))
                .memory_format(MemoryFormatOptional(MemoryFormat.Contiguous))
                .requires_grad(BoolOptional(true))
            val int_tensor = torch.tensor(LongPointer(1L, 2L), tensorOptions2)
            System.out.printf("Integer tensor created with requires_grad=True: %b%n", int_tensor.requires_grad())
            
            val result = int_tensor.mul(Scalar(2.0))  // 乘以浮点数
            System.out.printf("Result requires_grad: %b%n", result.requires_grad())
        } catch (e: RuntimeException) {
            System.out.printf("\n对整数张量设置requires_grad时出错: %s%n", e.message)
        }
        
        // 最佳实践：使用浮点张量
        val float_tensor = torch.tensor(DoublePointer(1.0, 2.0), torch.requires_grad(true))
        System.out.printf("\n已创建requires_grad=True的浮点张量: %b%n", float_tensor.requires_grad())
        
        // 06. 更复杂的计算图
        val x3 = torch.tensor(DoublePointer(1.0, 2.0))  // 输入数据，不需要梯度
        val w3 = torch.tensor(DoublePointer(0.5, -1.0), torch.requires_grad(true))  // 权重参数
        val b3 = torch.tensor(DoublePointer(0.1), torch.requires_grad(true))  // 偏置参数
        
        System.out.printf("\nx3 requires_grad: %b%n", x3.requires_grad())
        System.out.printf("w3 requires_grad: %b%n", w3.requires_grad())
        System.out.printf("b3 requires_grad: %b%n", b3.requires_grad())
        
        val intermediate = w.mul(x)
        System.out.printf("\nintermediate (w * x) requires_grad: %b%n", intermediate.requires_grad())
        
        val y3 = intermediate.add(b3)
        System.out.printf("y3 requires_grad: %b%n", y3.requires_grad())
        
        // 07. 检查grad_fn
        System.out.printf("\nx3.grad_fn: %s%n", x3.grad_fn())
        System.out.printf("w3.grad_fn: %s%n", w3.grad_fn())
        System.out.printf("b3.grad_fn: %s%n", b3.grad_fn())
        System.out.printf("intermediate.grad_fn: %s%n", intermediate.grad_fn())
        System.out.printf("y3.grad_fn: %s%n", y3.grad_fn())
        
        // 08. 反向传播示例
        val x4 = torch.tensor(DoublePointer(2.0), torch.requires_grad(true))
        val w4 = torch.tensor(DoublePointer(3.0), torch.requires_grad(true))
        val b4 = torch.tensor(DoublePointer(1.0), torch.requires_grad(true))
        
        val y4 = w4.mul(x4).add(b4)  // y = 3*2 + 1 = 7
        val loss = y4.mul(y4)  // loss = 7*7 = 49 (标量)
        
        // 反向传播之前，梯度为null
        System.out.printf("\nGradient for x before backward: %s%n", x4.grad())
        System.out.printf("Gradient for w before backward: %s%n", w4.grad())
        System.out.printf("Gradient for b before backward: %s%n", b4.grad())
        
        // 计算梯度
        loss.backward()
        
        // 反向传播之后，梯度被填充
        System.out.printf("\nGradient for x after backward: %s%n", x4.grad())  // d(loss)/dx = 42
        System.out.printf("Gradient for w after backward: %s%n", w4.grad())  // d(loss)/dw = 28
        System.out.printf("Gradient for b after backward: %s%n", b4.grad())  // d(loss)/db = 14
        
        // 09. 对非标量张量的反向传播
        val x_vector = torch.tensor(DoublePointer(2.0, 4.0), torch.requires_grad(true))
        val w5 = torch.tensor(DoublePointer(3.0), torch.requires_grad(true))
        val b5 = torch.tensor(DoublePointer(1.0), torch.requires_grad(true))
        
        // y_non_scalar 现在是非标量张量，包含两个元素：[7.0, 13.0]
        val y_non_scalar = w.mul(x_vector).add(b)
        
        try {
            y_non_scalar.backward()  // 这将导致错误
        } catch (e: RuntimeException) {
            System.out.printf("\nError calling backward() on non-scalar: %s%n", e.message)
        }
        
        // 使用gradient参数来解决这个问题
        val grad_tensor = torch.ones_like(y_non_scalar)
        y_non_scalar.backward(grad_tensor, BoolOptional(), true, TensorArrayRefOptional())
        
        System.out.printf("Gradient for x_vector after y_non_scalar.backward(gradient=...): %s%n", x_vector.grad())
        System.out.printf("Gradient for w after y_non_scalar.backward(gradient=...): %s%n", w.grad())
        
        // 释放资源
        x.close()
        w.close()
        b.close()
        y.close()
        z.close()
        x2.close()
        y2.close()
        w2.close()
        b2.close()
        x3.close()
        w3.close()
        b3.close()
        intermediate.close()
        y3.close()
        x4.close()
        w4.close()
        b4.close()
        y4.close()
        loss.close()
        x_vector.close()
        w5.close()
        b5.close()
        y_non_scalar.close()
        grad_tensor.close()
    }
}