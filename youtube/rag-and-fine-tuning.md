# How RAG, fine-tuning, LoRA, and RL fit together

**Watch:** [How RAG, Fine-Tuning, LoRA & RL Fit Together in One AI System](https://www.youtube.com/watch?v=m5FsWlrwFJM)

**Published:** November 5, 2026

**Published YouTube description:** [Read the full description](descriptions/rag-and-fine-tuning.txt)

You can give two analysts the same pile of reports and get two different shortlists. If your model keeps missing the articles your team would pick, first check whether it saw them. Then check whether it applied the same selection criteria your analysts use.

## What are you trying to change?

| Start | Decision | What to check |
|---|---|---|
| [01:22](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=82s) | Fine-tuning | Does the model keep making the same mistake even when it has the right information? |
| [02:41](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=161s) | Training signal | Do you have examples of good answers, preferences between answers, or a reward you can measure? |
| [03:41](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=221s) | LoRA and distillation | Which parameters will you update, and where will the examples come from? You can use a teacher’s examples to fine-tune a smaller model with LoRA. |
| [05:01](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=301s) | Retrieval | Does the system need fresh documents or private facts at the time of the request? |
| [07:36](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=456s) | A stronger base model | How well does a newer model do on the same examples with the same context? |
| [10:19](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=619s) | Total cost | Will inference savings cover expert labels, training, evaluation, and maintenance? |
| [13:20](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=800s) | Smaller models | How much volume do you have, and how much quality can you afford to give up on this task? |

## The two case studies

- At [08:40](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=520s), [Bridgewater and Thinking Machines](https://thinkingmachines.ai/news/learning-to-replicate-expert-judgment-in-financial-tasks/) use expert judgments to train a model on six financial information-filtering tasks.
- At [11:10](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=670s), [XY.AI](https://www.xy.ai/tech-behind-xyai/customer-specific-eob-parsers-serverless-fine-tuning) describes adapting document parsers to different customers and reports an extraction accuracy increase from 77% to 87%.

## Resources

- [Fine-tuning 101](../resources/fine_tuning_101.md) · [RAG roadmap](../resources/RAG_roadmap.md)
- [LoRA paper](https://arxiv.org/abs/2106.09685) · [Training language models with human feedback](https://arxiv.org/abs/2203.02155)
- [AI evals starter kit](ai-evals-starter-kit.md) for comparing versions on the same inputs.

## Transcript

_Full English auto-captions from the published video, lightly cleaned for names and technical terms. Each timestamp opens the video at that point._

**[00:00](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=0s)**

Fine-tuning is either dead or about to become one of the most important skills in AI, depending on who you ask. Now, in May 2026, OpenAI announced that it was winding down its self-service fine-tuning platform. So, you would think that if the biggest name in the industry is walking away from it, that must settle the question. Except that in the same year, Thinking Machines, Mistral, Fireworks, and a growing number of startups have been pouring tons of money into making fine-tuning easier and more accessible. So, somebody here must

**[00:30](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=30s)**

be wrong. And to make things more confusing, in June this year, Bridgewater, which is one of the world's largest hedge funds, shared how a much smaller model that they have fine-tuned outperformed some of the best frontier models on their own tasks, while also being nearly 14 times cheaper to run. I'm also going to show you how they managed to do this just in a minute. So, in this video, I'm going to break down what fine-tuning actually is and the different types of it, the three most popular arguments of why people think it's dead, and what some of the best AI

**[01:00](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=60s)**

teams are doing with it right now to build their own customized systems. And at the end, we'll also discuss whether it's still a skill worth learning if you're building AI systems today. Now, I've been building AI systems for over a decade now, first as a tech lead at AWS and now through my own company, LevelUp Labs. So, I'll be sharing a lot about what we have been seeing on the enterprise side as well. So, let's start with the basics. What exactly is fine-tuning? Now, when you use foundation models like GPT, Claude, or Gemini, you're working with a model

**[01:30](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=90s)**

that's already been trained on an enormous amount of data. Now, these models are pretty capable on their own, but they won't necessarily perform well on every task that you would give to them. Imagine, for example, that you're building an AI system for an insurance company that reads claims and decides whether they should be approved or rejected or even sent for manual review. Now, you could explain the company's policies in a prompt, give it a few examples of previous decisions, and ask it to follow the same process. But, let's say after you've done your evals, you figure out that it's making the same

**[02:00](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=120s)**

mistakes. Maybe it's struggling with insurance terminology or doesn't consistently apply the criteria that experienced underwriters would. One option, which is also the cheapest option to try first, is to do context engineering, which is to improve the prompt or give it better relevant context. But the other is to fine-tune the model on examples of the behavior that you want. And how you would do that is by taking an existing pre-trained model and continue training it on additional data. You update some or all of its parameters to learn patterns that are relevant to your task. Now, there

**[02:30](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=150s)**

are several types of fine-tuning, and all of them don't solve the same problem. So, let's understand all of these types. So, bear with me for a few minutes because this really matters for the rest of the video. Now, the first is supervised fine-tuning or SFT. You essentially provide examples of inputs and the outputs that you want your model to generate. In our insurance example, that might be past claims alongside decisions that were made by experienced underwriters. The model pretty much updates its weights using those examples. The second type is called preference optimization. Now, in this

**[03:00](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=180s)**

one, instead of only showing the model one desired response, you provide feedback about which responses are more preferred. Now, two responses might reach the same decision, but one might explain it better or follow the company's guidelines more accurately. And then there's the third type, which is reinforcement learning or RL. Now, here, the model generates responses or takes actions and receives a reward from an external feedback mechanism. That could be a reward model trained on human preferences or a programmatic check of whether the answer is correct. And the

**[03:31](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=211s)**

training process is designed in such a way that it encourages behavior that receives higher rewards. Those are different training approaches, but there's also the question of which parameters of the model do you go and update. In full fine-tuning, you update all of the model's parameters. And with the billions of parameters that these models can come with, it can be super expensive to do, which is why there's a cheaper way of doing this. It's called parameter efficient fine-tuning or PEFT. And some approaches used here commonly are called LoRA or low-rank adaptation,

**[04:01](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=241s)**

that lets you keep the original weights frozen and train a much smaller set of additional parameters. Now, this reduces both the memory as well as computer requirements. And there's also one final kind called distillation, where a more capable teacher model helps train a smaller student model through a generated set of examples or other training signals. Now, the student model isn't expected to match the teacher on just everything, but it might learn a particular task very well. And all of these techniques are not either or, they can pretty much work together. For instance, you could use a teacher to

**[04:31](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=271s)**

generate examples, SFT to train the student, and LoRA to reduce training costs. So, when someone says fine-tuning is dead, it matters which approach and which use cases they're really talking about. And now, if you're wondering which of these approaches you actually need to learn in 2026 and beyond, we'll get to that in a bit. Because that really depends on the three arguments that say fine-tuning is going to be dead, and these arguments also help explain why some teams don't even need to fine-tune at all. So, let's get straight into the dusk. Now, argument

**[05:01](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=301s)**

one is that RAG and long context windows have made fine-tuning unnecessary. Now, remember that fine-tuning is not a new idea. It's been around in machine learning for a long time, and historically, it was also one of the common ways in which you adapted a narrow model to a newer task. For example, you take an image recognition model trained on millions of images and fine-tune it to spot one type of defect in a manufacturing plant, or take a language model and fine-tune it to classify customer sentiments as positive or negative. And those kind of use

**[05:31](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=331s)**

cases. But when generative AI became popular, that significantly changed. Now, these general-purpose models could easily classify, summarize, extract, answer questions, or write code, all with just instructions and a few examples in the prompt. So, you no longer needed separate models for different tasks. However, the one problem that remained is that these models don't have access to your company's information or the latest data. So, that is where RAG helped, or retrieval augmented generation. Rather than train a model to remember company

**[06:02](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=362s)**

documents, you retrieve the relevant information and put it into the prompt. Now, as model context windows has grew to hundreds of thousands or even millions of tokens, for smaller document sets, you might not need retrieval at all. You could just supply the documents directly. So, that is the first argument, which is if a general purpose model can already do the task and can access the information that it needs, what are we really gaining by fine-tuning it? But, here's something that's important to understand, right? Giving a model information isn't the

**[06:32](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=392s)**

same as teaching it how to perform a task. Go back to the insurance example that we were talking about. If you want an assistant to answer policy questions, RAG might be enough. The model can already read documents and it pretty much needs the right policies to be retrieved. But, let's say you're building a system that evaluates complicated claims using the judgment of experienced underwriters, access to the policies alone might not be enough. The model could still struggle with ambiguous cases or with patterns that experts recognize just from their

**[07:02](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=422s)**

experience. You'd still want evals to prove it, but training on expert decisions is pretty much where most companies look at. So, the first argument holds when the missing piece is information or when the general model already performs well enough. It doesn't prove that training or fine-tuning is unnecessary when the model consistently struggles with the task itself, which has probably taken people years of experience to learn and just showing it a bunch of information or policy might not be helpful in order to make it

**[07:32](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=452s)**

perform better in the task. Now, that brings us to argument two, which is even if fine-tuning improves your model today, what happens when tomorrow's model or the next generation of models are already getting so much better? So, that's pretty much argument two, which is foundation models are getting better anyway and tasks that challenge top models just a few years or even a few months ago can now be handled by smaller and cheaper models. So, imagine you spend weeks collecting examples, fine-tuning a model, evaluating it and

**[08:02](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=482s)**

deploying it and just a week after you ship, a new foundation model arrives that matches it on your own evals with no fine-tuning at all. Now, you're put in this position where you have to decide whether to keep your custom model, switch, or fine-tune all over again. So, why not just keep upgrading to the best general models instead of building our own infrastructure? Now, this is a reasonable argument, right? And it's something that most companies are struggling with. But, also remember here's where you need to use some domain expertise and nuance because improvements in general capability don't

**[08:32](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=512s)**

necessarily translate into improvements on every specialized task. And this is also where I want to bring in the Bridgewater example. So, here's what happened, right? In June of 2026, Bridgewater Associates published a case study along with Thinking Machines Lab on replicating expert judgment in financial information filtering. And the whole use case was that investment professionals sift through news, reports, filings, and research on an everyday basis. And one recurring decision is whether a document is actually relevant to an investment

**[09:02](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=542s)**

question or not. Now, that would sound very simple, but the judgment can be very difficult to explain in just one prompt. Bridgewater ended up testing frontier models on six information filtering tasks. And with just good prompt engineering and context engineering methods, their accuracy was roughly about 50%. Now, with better prompts, context, and expert guidance, it brought that to around 75%, but their requirements demanded more. So, what they ended up doing is they trained an open weight Gwen model on examples

**[09:32](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=572s)**

shaped by their own experts, and they used reinforcement learning as well as distillation. Now, turns out that the fine-tuned model reached about 84.7% accuracy. However, the strongest frontier model that they tested had only about 78%. That's a reduction of nearly 30% in the error rate. And not only that, they reported that inference was about 13.8 times cheaper per task. So, if a customized model performs better on your workload today or serves it at a substantially lower cost, waiting for a

**[10:03](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=603s)**

hypothetical future model isn't automatically the right business decision, right? The real question you should be asking is how long that performance or cost advantage last and whether it's valuable enough to justify fine-tuning now. Which brings us to the last and third argument, which is the most practical one here, which is even if the custom model performs better, is it worth maintaining for me as a company? So, argument three is fine-tuning is too expensive to maintain. Now, training a model that works in an experiment is only one part

**[10:33](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=633s)**

of the job. Think about it, you need good training data, often labeled by domain experts. You need to evaluate whether the model actually improved and make sure that it hasn't gotten worse on other important cases. Post that, you'll also have to take care of the deployment, the serving on your own infrastructure or through a provider, and keep monitoring it as the requirements change. Now, compare all of that work with just calling a foundation model through an API. You don't need a training pipeline, and adapting to a new model might be fairly straightforward if

**[11:03](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=663s)**

it passes your evals. So, the operational cost with fine-tuning is very real. But, there's an interesting example from this company called XY.AI, which is a healthcare AI company building systems that extract structured information from explanation of benefits documents. Now, these are the kind of documents that can vary across insurers. So, this company wanted to adapt models for different customer formats. Initially, its engineers managed training and serving infrastructure themselves using tools like vLLM, Anyscale, and all of this. And that

**[11:33](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=693s)**

infrastructure work was usually restricting them to maybe one or two experiments per week. So, what they ended up doing is they moved to Together AI's managed fine-tuning platform. And according to XY.AI's Feb 2026 case study, they went from weekly experiments to multiple runs per day, reduced infrastructure costs by two or three times, and also improved their extraction accuracy from 77% to about 87%. And the most important point for you here as a builder is to understand that the biggest bottleneck for this

**[12:03](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=723s)**

company wasn't the training technique. It was just everything required in order to run the experiments on their own infrastructure, which is where services like Fireworks and Thinking Machines are part of the broader shift towards accessing training compute through APIs rather than managing every GPU yourself. And depending on the provider, you can use hosted inference or export the model and deploy it elsewhere. Now, that removes the infrastructure work, not the need for good data or evaluations, and that isn't really free. But remember that it pretty much changes who can

**[12:34](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=754s)**

realistically experiment with fine-tuning. And there's another side argument for fine-tuning that has nothing to do with cost at all. So, Satya Nadella wrote a recent essay on something called the reverse information paradox, where he raises the question of who captures the organizational learning that are created by these AI systems. A company might want to retain the expert feedback and examples it accumulates and use them to improve the models that it can control. Now, that doesn't necessarily mean every company needs to fine-tune, but going this route means

**[13:05](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=785s)**

you can own your data and evals without training the model. But it does mean that inference price is not the only consideration. It's about companies wanting to own their data and make sure they control the ecosystem without giving it away to external providers. So, those are the three biggest arguments against fine-tuning. But what's interesting is that despite all of these concerns, some companies are still investing in training smaller and specialized models and pretty much fine-tuning smaller models. And we're seeing that when we work with enterprises as well at LevelUp Labs,

**[13:35](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=815s)**

where a lot of companies that are already ahead in the maturity curve for AI are exploring how they can cut on their costs and latencies and also own their intelligence as a company. Now, remember that the goal for these companies is not to build something as capable as GPT or Claude or general models. It's almost the opposite, actually. Now, think about how a company uses AI. It might call a frontier model classify a document, extract a few fields, or route a customer request, which means it doesn't necessarily need

**[14:05](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=845s)**

all of those models' capabilities for the jobs that it has. Now, imagine processing millions of support tickets each month. If a smaller model routes those tickets with comparable accuracy at a lower inference cost, the savings could be much higher at that scale. And that's where fine-tuning mechanisms like distillation might become way more interesting to these companies. However, remember these companies are also still thinking about the economics that depend on call volume, the training cost, and whether these smaller models meet the quality requirements. And if you have a

**[14:36](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=876s)**

few thousand API calls that are being done, it's really hard to justify fine-tuning a model. But for millions of repetitive requests, that calculation can look way different. As we kind of teased this idea before, cost is not the only factor for companies as well. Some enterprises really care about where their models run, who controls updates, and how data is handled. Now, Samsung in September 2026 announced a partnership with Mistral, and that's pretty much to build customized AI systems running within Samsung's controlled enterprise

**[15:07](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=907s)**

environment, and that's an illustration of the demand that fine-tuning is having. And that's also the kind of pattern that I've been noticing, that the choice is not always an either/or. It's not will I be using just frontier models or just fine-tuning, but a hybrid where difficult and broad tasks can be handed off to frontier models, but smaller tasks that are more repetitive in nature can be handled by fine-tuned specialized models. Given that the performance or cost advantage is measurable and significant, which means the question isn't really whether

**[15:37](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=937s)**

fine-tuning is dead, it's whether it's dead for your workload. So, after having discussed all of this, what do you think? Is fine-tuning really dead? Well, in my opinion, I don't think it is, but I also don't think companies should be rushing to fine-tune models because a lot of companies underestimate one barrier, which is the data that's needed for fine-tuning. Even in the Bridgewater example I gave you, expert-labeled examples were critical to capturing the judgment they wanted the model to learn, and just having better fine-tuning APIs or solutions can't solve that for them.

**[16:08](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=968s)**

Which means you still need good-quality data as well as evals to prove that your training actually helped. And these examples that we went through can also have their limitations. For instance, Bridgewater tested about six tasks against the models available at that time, and XY.AI's results are also company reported. So, there's no definitive proof that custom models are generally better than frontier models. It just shows that fine-tuning can make sense for specific workloads, keeping in mind the cost and performance benefits that it can bring in. So, as an AI

**[16:38](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=998s)**

builder, should you be learning fine-tuning? Well, yes, but I would highly encourage you to learn the judgement and not behind fine-tuning. In all of the cases that we discussed so far, what mattered more was the judgement, knowing when to fine-tune, which approach fits the problem, and how to prove that it actually worked. Now, a lot of existing platforms like Thinking Machines, Mistral, etc. will make training of fine-tuning easier, but they can't help you decide what kind of training is required, whether you need SFT, RL, you

**[17:08](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=1028s)**

don't need fine-tuning at all, what kind of data might make sense. All of that judgement is still required for someone building AI products. And from what we are seeing at LevelUp Labs, most enterprises are still learning how to get value from existing frontier models. So, I expect the adoption to be a little more slow and gradual, which is OpenAI winding down its fine-tuning platform might be more of a strategic decision than a sign that fine-tuning is becoming irrelevant. Now, as a frontier model company, they might be choosing to focus their resources on improving their

**[17:39](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=1059s)**

general purpose models rather than maintaining custom versions of constantly evolving models, and that's also where companies like Thinking Machines and Mistral see an opportunity to serve a market that OpenAI is no longer prioritizing. So, I don't think anyone is necessarily headed in the wrong direction here. They're just making different bets on where the value is. And if you've been wanting to see the same question asked about RAG, because a lot of people said that RAG was dead, too, I made a whole video on that as well, and the answer is way more

**[18:09](https://www.youtube.com/watch?v=m5FsWlrwFJM&t=1089s)**

interesting than you'd expect. You can find it right here in the video. these style of deep researched videos, please consider subscribing. It really helps my work. All the very best.
