---
title: "Demystifying LoRA Fine Tuning"
description: "Everything you need to learn about LoRA fine-tuning, from theory and inner workings to implementation with Hugging Face PEFT."
date: 2024-04-25
tags: [lora, fine-tuning, llm, peft, deep-learning]
canonical: "https://medium.com/@ransakaravihara/demystifying-lora-fine-tuning-e43597a0ad8f"
---

# Demystifying LoRA Fine Tuning

> Everything you need to learn about LoRA fine-tuning, from theory, and inner working to implementation.

![Photo by Quino Al on Unsplash](../../Images/demystifying-lora/01-cover.jpg)

## Introduction

In the current era of the Language Model (LLM), we can observe that many models are being released more frequently. However, most of these models are not ready for immediate use. Therefore, we need an additional adaptation stage to customize the model according to our specific domain. This stage is called fine-tuning. During fine-tuning, the weights of the model are adjusted. Depending on how we modify the model's weights, we can classify fine-tuning strategies into a few categories.

1. Update each parameter in the model.
2. Add additional parameter layers as extension layers to the current model, and update those weights while keeping the original model weights frozen. This will increase the model depth, hence increasing inference time.
3. Add a dense layer to model and optimize it during adaptation, while keeping the pre-trained weights frozen.

Throughout this article, we will discuss LoRA fine-tuning, explain why it's a more efficient fine-tuning strategy compared to other options, and list its advantages and disadvantages.

## What is LoRA

LoRA is short for Low-Rank Adaptation. LoRA injects trainable rank decomposition matrices into selected pre-trained layers while keeping pre-trained weights frozen.

When I first learned about LoRA, I had two questions when reading LoRA's abstract. Those are

1. What are rank decomposition matrices?
2. What is the difference between LoRA, Adapters, and fine-tuning?

I will be using these two questions to explain LoRA. Let's begin!

## 1. What are rank decomposition matrices?

Rank decomposition matrices refer to matrices that are decomposed into a product of matrices. The goal here is to reduce the number of trainable parameters by representing large matrices using two smaller matrices. Let's take an example. Assuming we have a 10 x 10 matrix we can represent this using 10 x r and r x 10 matrix; where r is the rank of a source matrix.

![Rank decomposition matrix example](../../Images/demystifying-lora/02-rank-decomposition.png)

In the initial 10 x 10 matrix we had 100 elements, in AI lingo it is called trainable parameters. But after decomposition it reduces into `10 x 2 + 10 x 2 = 40` parameters. In this example, this sounds less. But in a real-world example, this is huge compute and memory save!

## 2. What is the difference between LoRA, Adapters, and fine-tuning?

LoRA and adapters differ in their initialization process. Adapters add extra layers to the original model, which increases the neural network's depth and causes additional latency during the inference phase.

![Adapters architecture](../../Images/demystifying-lora/03-adapters-architecture.png)

As we can see this additional latency is problematic in latency-sensitive applications. Therefore we should be aware of some additional approaches we can take to prevent it. What if we do the following,

![Regular fine-tuning architecture](../../Images/demystifying-lora/04-regular-finetuning.png)

> The method described in the above diagram is called regular finetuning

As shown in the third diagram, the model learns a new task while maintaining its depth by combining pre-trained and learned weights before the output layer.

But this approach again has several inefficiencies.

1. The training effort is significant because we need to update the same number of parameters as the pre-trained model.
2. Training a massive model for each task is not feasible due to computing and memory requirements.

To tackle these challenges, researchers have introduced LoRA, which involves reducing the learnable parameters in newly initialized layers.

> How does LoRA reduce learnable parameter count?

Well, that is where the previously discussed rank decomposition of the matrix comes into play. Here, instead of training large parameter matrices ($\Delta W$) what we going to do is use smaller two matrices ($A$ & $B$) to approximate the large matrix ($\Delta W$).

![LoRA rank decomposition approximation](../../Images/demystifying-lora/05-lora-decomposition.png)

Let's assume that our $W$ matrix has a size of 2,500 x 2,500, which means we have a total of 6.25 million parameters. Now, suppose we select $r$ as 8. This results in having two LoRA matrices of size 2,500 x 8 and 8 x 2,500, respectively. In this case, the total number of trainable parameters is 40,000, which is a reduction of approximately 156 times.

In summary, we can represent new weights as below,

$$
\begin{aligned}
\text{weight}_{\text{new}} &= W + \Delta W \\
\Delta W &= W_A \cdot W_B \\
\therefore \text{weight}_{\text{new}} &= W + W_A \cdot W_B
\end{aligned}
$$

In the original paper, researchers introduced a scaling factor for $\Delta W$. This controls the degree of weights we should put on LoRA weights. The final equation looks like this;

$$
\text{weight}_{\text{new}} = W + \frac{\alpha}{r} \cdot (W_A \cdot W_B)
$$

In this equation, $\alpha$ is another hyperparameter we should tune.

## Practical Implementation Details

When implementing LoRA for similar tasks my go-to solution is Hugging Face's [PEFT](https://huggingface.co/docs/peft/en/index) library. To install it, you can use the `pip` command. After the installation, we can customize the LoRA settings as per our requirements. We can choose which layers to add LoRA, LoRA Alpha, Rank parameter, and more. While selecting Alpha, it's recommended to set it to two times $r$.

## Conclusion

LoRA fine-tuning is a type of parameter-efficient fine-tuning that involves fewer learnable parameters due to matrix approximation. One of its advantages is that we can have multiple LoRA weights specialized for different tasks, which can be swapped based on the task we are working on. The small size of LoRA makes it easy to store and swap between models. However, swapping delays could be an issue in some cases, so it's important to be mindful of when to use regular fine-tuning, adapters, and LoRA.

_All images, unless otherwise noted, are by the author._

## References

- [LoRA Paper](https://arxiv.org/pdf/2106.09685.pdf)
- [Target modules for applying PEFT LoRA on different models](https://stackoverflow.com/questions/76768226/target-modules-for-applying-peft-lora-on-different-models)
- [Hugging Face PEFT Blog](https://huggingface.co/blog/peft)

*This article was originally published on [Medium](https://medium.com/@ransakaravihara/demystifying-lora-fine-tuning-e43597a0ad8f).*
