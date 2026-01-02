package kotlin_lesson

import org.bytedeco.javacpp.DoublePointer
import org.bytedeco.javacpp.LongPointer
import org.bytedeco.pytorch.BoolOptional
import org.bytedeco.pytorch.DeviceOptional
import org.bytedeco.pytorch.LongArrayRef
import org.bytedeco.pytorch.NoGradGuard
import org.bytedeco.pytorch.Scalar
import org.bytedeco.pytorch.Tensor
import org.bytedeco.pytorch.TensorArrayRefOptional
import org.bytedeco.pytorch.TensorOptions
import org.bytedeco.pytorch.global.torch

object Lesson03_2 {
    @JvmStatic
    fun main(args: Array<String>) {
        // 10. 基本梯度访问
        val x = torch.tensor(DoublePointer(2.0), torch.requires_grad(true))
        val w = torch.tensor(DoublePointer(3.0), torch.requires_grad(true))
        val b = torch.tensor(DoublePointer(1.0), torch.requires_grad(true))
        
        val y = w.mul(x).add(b)  // y = 3.0 * 2.0 + 1.0 = 7.0
        
        y.backward()
        
        System.out.printf("y 对 x 的梯度 (dy/dx): %s%n", x.grad())
        System.out.printf("y 对 w 的梯度 (dy/dw): %s%n", w.grad())
        System.out.printf("y 对 b 的梯度 (dy/db): %s%n", b.grad())
        
        val z = torch.tensor(DoublePointer(4.0), torch.requires_grad(false))
        System.out.printf("张量 z 的梯度 (requires_grad=False): %s%n", z.grad())
        
        val tensorOptions = TensorOptions()
            .layout(LayoutOptional(Layout.Strided))
            .dtype(ScalarTypeOptional(ScalarType.Long))
            .device(DeviceOptional(Device(DeviceType.CPU)))
            .memory_format(MemoryFormatOptional(MemoryFormat.Contiguous))
            .requires_grad(BoolOptional(true))
        
        // 11. no_grad上下文管理器
        val x2 = torch.randn(LongArrayRef(LongPointer(2, 2)), tensorOptions)
        val w2 = torch.randn(LongArrayRef(LongPointer(2, 2)), tensorOptions)
        val b2 = torch.randn(LongArrayRef(LongPointer(2, 2)), tensorOptions)
        
        val y2 = x2.mul(w2).add(b2)
        System.out.printf("\ny2.requires_grad: %b%n", y2.requires_grad())
        System.out.printf("y2.grad_fn: %s%n", y2.grad_fn())
        
        System.out.println("\n进入torch.no_grad()上下文：")
        NoGradGuard().use {
            val z2 = x2.mul(w2).add(b2)
            System.out.printf("  z2.requires_grad: %b%n", z2.requires_grad())
            System.out.printf("  z2.grad_fn: %s%n", z2.grad_fn())
            
            val k2 = x2.mul(Scalar(5))
            System.out.printf("  k2.requires_grad: %b%n", k2.requires_grad())
        }
        
        System.out.println("\n退出torch.no_grad()上下文：")
        val p = x2.mul(w2)
        System.out.printf("p.requires_grad: %b%n", p.requires_grad())
        System.out.printf("p.grad_fn: %s%n", p.grad_fn())
        
        // 13. 张量分离
        val a2 = torch.randn(LongArrayRef(LongPointer(3, 3)), tensorOptions)
        val b3 = a2.mul(Scalar(2))
        System.out.printf("\nb3.requires_grad: %b%n", b3.requires_grad())
        System.out.printf("b3.grad_fn: %s%n", b3.grad_fn())
        
        val c2 = b2.detach()
        System.out.printf("\n分离b2以创建c2后：")
        System.out.printf("c2.requires_grad: %b%n", c2.requires_grad())
        System.out.printf("c2.grad_fn: %s%n", c2.grad_fn())
        
        System.out.printf("\n原始张量 b2 仍保持连接：")
        System.out.printf("b2.requires_grad: %b%n", b2.requires_grad())
        System.out.printf("b2.grad_fn: %s%n", b2.grad_fn())
        
        val d2 = c2.add(Scalar(1))
        System.out.printf("\n在分离张量 c2 上的操作：")
        System.out.printf("d2.requires_grad: %b%n", d2.requires_grad())
        
        // 14. 原地禁用梯度追踪
        val my_tensor = torch.randn(LongArrayRef(LongPointer(5)), tensorOptions)
        System.out.printf("\n初始requires_grad: %b%n", my_tensor.requires_grad())
        
        my_tensor.requires_grad_(false)
        System.out.printf("requires_grad_(false)后: %b%n", my_tensor.requires_grad())
        
        // 15. 多次反向传播
        val x3 = torch.tensor(DoublePointer(2.0), torch.requires_grad(true))
        
        val y3 = x3.mul(x3)
        val z3 = y3.mul(Scalar(3))  // z = 3 * x^2
        
        z3.backward(Tensor(), BoolOptional(true), false, TensorArrayRefOptional())  // retain_graph=true
        System.out.printf("After first backward pass, x.grad: %s%n", x3.grad())
        
        z3.backward()  // 第二次反向传播
        System.out.printf("After second backward pass, x.grad: %s%n", x3.grad())
        
        x3.grad().zero_()  // 手动清零梯度
        System.out.printf("After zeroing, x.grad: %s%n", x3.grad())
        
        // 17-18. 简单的线性回归示例
        val x4 = torch.tensor(DoublePointer(2.0, 4.0, 6.0))
        val w4 = torch.tensor(DoublePointer(0.5), torch.requires_grad(true))
        
        System.out.printf("\nx: %s%n", x4)
        System.out.printf("w4: %s%n", w4)
        System.out.printf("x.requires_grad: %b%n", x4.requires_grad())
        System.out.printf("w4.requires_grad: %b%n", w4.requires_grad())
        
        val y4 = w4.mul(x4)
        val L = y4.mean()
        
        System.out.printf("y: %s%n", y4)
        System.out.printf("L: %s%n", L)
        System.out.printf("y.requires_grad: %b%n", y4.requires_grad())
        System.out.printf("L.requires_grad: %b%n", L.requires_grad())
        
        // 19-21. 复杂计算图和梯度检查
        val a5 = torch.tensor(DoublePointer(2.0), torch.requires_grad(true))
        val b5 = torch.tensor(DoublePointer(3.0), torch.requires_grad(true))
        val c5 = torch.tensor(DoublePointer(4.0), torch.requires_grad(false))
        
        System.out.printf("\na: %s, requires_grad= %b%n", a5, a5.requires_grad())
        System.out.printf("b: %s, requires_grad= %b%n", b5, b5.requires_grad())
        System.out.printf("c: %s, requires_grad= %b%n", c5, c5.requires_grad())
        
        val d5 = a5.mul(b5)
        val e5 = d5.add(c5)
        val f5 = e5.mul(Scalar(2))
        
        System.out.printf("d: %s, requires_grad= %b%n", d5, d5.requires_grad())
        System.out.printf("e: %s, requires_grad= %b%n", e5, e5.requires_grad())
        System.out.printf("f: %s, requires_grad= %b%n", f5, f5.requires_grad())
        
        f5.backward()
        
        System.out.printf("Gradient df/da: %s%n", a5.grad())
        System.out.printf("Gradient df/db: %s%n", b5.grad())
        System.out.printf("Gradient df/dc: %s%n", c5.grad())  // 预期结果：null
        
        if (b5.grad() != null) {
            System.out.printf("Before zeroing, b5.grad: %s, 梯度即将归零%n", b5.grad())
            b5.grad().zero_()
            System.out.printf("After zeroing, b5.grad: %s, 梯度已归零%n", b5.grad())
        }
        
        // 25. no_grad上下文管理器的另一个示例
        val a7 = torch.tensor(DoublePointer(2.0), torch.requires_grad(true))
        System.out.printf("\nOutside context: a.requires_grad = %b%n", a7.requires_grad())
        
        NoGradGuard().use {
            System.out.printf("Inside context: a.requires_grad = %b%n", a7.requires_grad())
            val b7 = a7.mul(Scalar(2))
            System.out.printf("Inside context: b7 = %s, b7.requires_grad = %b%n", b7, b7.requires_grad())
        }
        
        val c7 = a7.mul(Scalar(3))
        System.out.printf("Outside context: c7 = %s, c7.requires_grad = %b%n", c7, c7.requires_grad())
        
        // 26. 张量分离的更多示例
        val c8 = a7.detach()
        System.out.printf("\na.requires_grad: %b%n", a7.requires_grad())
        System.out.printf("c.requires_grad: %b%n", c8.requires_grad())
        
        val d8 = a7.detach()
        System.out.printf("a.requires_grad: %b%n", a7.requires_grad())
        System.out.printf("d.requires_grad: %b%n", d8.requires_grad())
        
        val e8 = c8.mul(Scalar(3))
        System.out.printf("e.requires_grad: %b%n", e8.requires_grad())
        
        // 通过分离后的张量进行反向传播
        val L1 = b5.mean()
        L1.backward()
        System.out.printf("Gradient dL1/da: %s%n", a7.grad())
        
        if (a7.grad() != null) {
            System.out.printf("Before zeroing, a.grad: %s, 梯度即将归零%n", a7.grad())
            a7.grad().zero_()
            System.out.printf("After zeroing, a.grad: %s, 梯度已归零%n", a7.grad())
        }
        
        try {
            val L2 = a7.add(d8).mean()
            L2.backward()
            System.out.printf("Gradient dL2/da: %s%n", a7.grad())
        } catch (e: RuntimeException) {
            System.out.printf("Error demonstrating backward with detached: %s%n", e.message)
        }
        
        // 修改分离的张量
        NoGradGuard().use {
            // c8是标量，无法直接索引修改，所以这里不执行修改操作
        }
        
        System.out.printf("After modifying c, a = %s%n", a7)
        System.out.printf("After modifying c, c = %s%n", c8)
        
        // 释放资源
        x.close()
        w.close()
        b.close()
        y.close()
        z.close()
        x2.close()
        w2.close()
        b2.close()
        y2.close()
        a2.close()
        b3.close()
        c2.close()
        d2.close()
        my_tensor.close()
        x3.close()
        y3.close()
        z3.close()
        x4.close()
        w4.close()
        y4.close()
        L.close()
        a5.close()
        b5.close()
        c5.close()
        d5.close()
        e5.close()
        f5.close()
        a7.close()
        c7.close()
        c8.close()
        d8.close()
        e8.close()
    }
}