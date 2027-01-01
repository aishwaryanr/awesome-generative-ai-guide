# How LLMs are built and trained

**Watch:** [OpenAI Engineer Explains How LLMs Are Built and Trained](https://www.youtube.com/watch?v=B9m1T-ewQyE)

**Published:** December 30, 2026

**Published YouTube description:** [Read the full description](descriptions/how-llms-work.txt)

What should an airline tell a passenger whose flight was canceled? In this example, the airline offers a refund or a travel credit worth 120% of the fare. Follow that policy and the passenger’s question through the model, one token at a time.

## Inside the model

| Start | Topic | What to look for |
|---|---|---|
| [00:56](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=56s) | Tokens and embeddings | How the tokenizer splits the message and how the model represents each piece as numbers |
| [04:22](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=262s) | From RNNs to transformers | What changes when the model can process the input tokens in parallel |
| [06:22](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=382s) | Attention | How the words in the cancellation policy help the model interpret the passenger’s question |
| [10:32](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=632s) | Next-token prediction | How the model scores possible next tokens and how temperature affects the choice |
| [12:38](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=758s) | Training | What the model learns from pre-training, supervised examples, and human preferences |
| [17:32](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1052s) | Reasoning | Why a harder question can take more computation before the answer appears |
| [20:24](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1224s) | Context and knowledge cutoff | How an application can supply a policy that changed after training |
| [24:16](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1456s) | Costs and model access | How input and output tokens affect cost, and what you get with open weights |
| [27:09](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1629s) | ChatGPT | Which parts of the experience come from the application around the model |

## Resources and sources

- [AI System Design Bootcamp](ai-system-design-bootcamp.md) · [Lecture 1 on AI fundamentals](ai-fundamentals.md) · [Quizzes and assignments](https://education.levelup-labs.ai/bootcamp)
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) explains the use of byte pair encoding for subword tokenization.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) introduces the transformer architecture.
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) describes supervised fine-tuning and learning from ranked answers.

## Transcript

_Full English auto-captions from the published video, lightly cleaned for names and technical terms. Each timestamp opens the video at that point._

**[00:00](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=0s)**

More than a billion people use ChatGPT every week, and very few understand how it actually works. You've probably heard of terms like tokens, transformers, context windows, attention, reasoning models when trying to understand how these LLMs work. So if you've been wanting to get better at this, but thought that it would be too technical, then this video is for you. I have around 12 years of experience building AI systems, including most recently at OpenAI, and I'll break down this step by step in a beginner friendly way for you. We'll understand how LLMs learn, how they come up with the answers, what reasoning models are, and why they

**[00:30](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=30s)**

sometimes get things wrong. By the end of this video, you'll know what happens inside the model when you hit send, how it actually was trained, how concepts like context windows, token costs, open versus closed models should shape the AI systems that you're going to build. And if you landed on this video first, this is the lecture two of our completely free AI system design bootcamp. You can sign up for the full course and access all the free lectures, hands-on labs, and quizzes. You'll find the links along with the instructions for earning a certificate in the description. So let's get started. To understand how LLMs work

**[01:00](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=60s)**

better, let's take an example of an airline support agent. Um, we'll use this example throughout this lecture so that you will have like a focused understanding of how each part works better. So let's say the LLM was given a airline's policy saying that if the airline cancel, you either get a refund or you get a travel credit of 120%. And now you as a customer, um, sends a message saying that my flight AI 42 was canceled. What are my options? Now, when you talk to ChatGPT, you see sentences appearing at a at a whole, but that's

**[01:30](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=90s)**

not how LLMs really work. They actually work by generating word by word or like token by token that we'll see soon. And essentially all of this process happens in a sequential way. So the first letter or the first word is generated via, and then the existing policy, the user message, and the first word that you've already generated, all of it goes back into the cycle again, and LLM generates the second word and so on and so forth. And then that's how like a sentence gets generated. It just looks faster because you are using GPUs to essentially do this in a

**[02:00](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=120s)**

way. Now, how does the model actually generate these words? So the model doesn't know exactly what is the word that actually answers this question. Instead, it generates a probability over like the entire set of dictionary of words or tokens and selects the one with the highest probability. So for example, if the model produced, we're sorry, your flight was canceled, you can choose a full and if this is the sentence that it's generated so far, it has to predict the next word. It has generated a probability over like this list of words over here, and then looks like it the refund actually got 62% and that is the

**[02:32](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=152s)**

word that it is selecting. So essentially the key thing to keep in mind is the LLMs are going to generate the words or generate the answers in a sequential manner. But now let's look into look in into the LLMs understand how they basically work and what does it actually mean to generate each of these words. So firstly, let's understand how the model understands English or or any other language. So when we give LLMs a text input, it's not that the models understand directly the alphabets or the characters that you're providing it. It actually gets converted into numbers

**[03:03](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=183s)**

underneath. And that is the process of tokenization. Tokenization is essentially splitting large sentences in English into smaller parts that is exactly understandable by the model. And a token is not necessarily a word. It can be a word, it can be a combination of words, or sometimes a larger word can be split into multiple smaller tokens. And all of these tokens are representations that are learned when the LLMs are trained. And this is done by a process called byte pair encoding. You can look up more

**[03:33](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=213s)**

information about this in the description and in the resources as well. So we've seen that a sentence can be split into tokens, but what exactly does a token mean? A token essentially is a vector which is a collection of numbers that is going to represent or map the meaning of that token into like a larger space. Uh for example, for illustration, think of it like a 2D space where you have like multiple points lying around and the idea of these tokens or the vectors is that they're going to be placed spaced accordingly to similar words. So for

**[04:04](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=244s)**

example, refund is going to be uh similarly placed around reimbursement, credit, voucher kind of words, but then it's going to be far uh from words like apologize, regret and stuff like that. And this is how uh a given sentence is converted into tokens and these tokens are the way that the model actually sees the input that you're providing. To understand better how uh Transformers and LLMs change the way uh natural language processing works, it's better to look at uh how previous models used to do this. So if you take an example of a recurrent neural network, RNN, it

**[04:34](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=274s)**

essentially transforms or like looks at uh the sentences in a sequential manner. So if you have a large uh sentence, which is uh like my flight was canceled options and we are sorry and choose a full. So all of these tokens are being processed one by one sequentially and RNNs hold something called a memory, which gets transformed over time as it is looking at like newer tokens. And this memory is fixed size and this is holding a representation of whatever was learned throughout the sentence. So no matter how longer the input is, the model was still holding like a fixed

**[05:04](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=304s)**

size memory to understand or capture the essence of the input. So this had a few problems. One is parallelizability. Uh this is not parallelizable because each input token was being processed sequentially, which was kind of making it a very really slow system. And then uh because you have only like a a limited size memory and each word is being processed sequentially, uh if a word depends on like words much earlier in the sentence, it was really hard to capture that meaning or the dependence exactly. All of this changed when in 2017, a group of researchers from Google

**[05:35](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=335s)**

published a paper called Transformer, which overcame many limitations of the previous models. So the key idea of the Transformer is that every token can actually look at all the tokens before that in the input and be able to extract uh information from those tokens in terms of dependencies and pick what exactly matters. This way, you are not limited to having a single fixed size memory representation of uh what is happening in the input and each uh token got to pick exactly what are the that

**[06:05](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=365s)**

matter or like give it extra meaning. And this is essentially like, you know, making uh it more paralyzable because you can process each token at a time without having to wait for the previous tokens to completely get processed. Uh it is still going to generate one word at a time, but we'll see how it exactly means. So, when I say the each token is able to look at the previous tokens and extract that information, this is the mechanism called attention. So, the attention is the mechanism where each token is looking back at the distribution of tokens before and paying

**[06:36](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=396s)**

attention to the important ones. For example, in this particular scenario, when we are predict trying to predict the word after full, you can see that only some uh words are actually meaningful to make sense of the word full. For example, the refund, the credit, the canceled, and the options, all of these words kind of give more meaning to the full, exactly describing what it means in this current context rather than just the dictionary definition of full. So, this is the attention mechanism and this attention

**[07:06](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=426s)**

is something that is learned by training the model over time and which we'll get into sooner. So, this attention was uh fundamentally changing how language was modeled as well as how multiple tokens can be processed in parallel using uh processors like GPUs. Now, all of this uh mechanism is isolated or like, you know, captured into something called a transformer block, which is essentially a a neural network which is going to take the words or the tokens uh that are coming as an input and once they pass through this transformer block, they get added more

**[07:36](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=456s)**

value. For example, if you take the word canceled, the canceled could mean anything, canceled an order, canceled a flight, canceled a phone or something like that. But once uh once they pass through this transformer block, it looks at the previous uh tokens that actually add meaning to it, uh makes it more contextually relevant, saying that canceled belongs to, okay, the airlines canceled the flight. Similarly, you can see token in the input getting a more richer input or representation by passing through this transformer block. Now, what's exactly inside this transformer block? A transformer block

**[08:06](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=486s)**

is essentially a neural network which is which is basically made up of weights and neurons which are going to multiply the tokens that we have uh created for each input and then result in more numbers. If you are unfamiliar with how neural networks work, we have actually covered all of this in the lecture one, which you can uh visit to get a deeper understanding and we've also added more resources in our portal and then you can come back and continue and watch this video. Now, uh what does an LLM has to do with all of this transformers and neural networks? So, an LLM is essentially a

**[08:37](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=517s)**

stack of a lot of these transformers that are built on top of each other. So, when you take the input, which is like a list of tokens, each token has a vector representation. Now, all of this uh input tokens can be passed through the first block of transformer and all of these uh tokens essentially get transformed, which is why the name transformer, into a richer meaning. And it is not sufficient to have just like one block of transformer because it only captures a certain level of dependencies. If you stack on enough number of these blocks of transformers,

**[09:07](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=547s)**

it is known to have like a very uh good dependency extraction and uh convert like a richer meaning of this. For example, for the discussion that we have been uh using in the airline support assistant, if you take the entire sentence, you can see that the first block, the cancelled and the uh policy is kind of like um getting a dependency that is being used and the cancelled token or the representation of the vector is becoming better uh by gaining context. And then when you pass this uh to the second uh block of transfer block

**[09:37](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=577s)**

of transformer, all of the tokens are going to look at the previous ones and for example, the options vector is going to pick up information from the cancelled so that it understands that okay, options for a cancelled flight is what we're talking about. And then so on as it's moving to the next block, if it is looking at the word full, then it looks at the options and then understands that okay, we are going to suggest something about uh a full something, which is essentially talking about options for a cancelled flight. So, it is tying together all of the

**[10:07](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=607s)**

interpretations that are for each of the uh input tokens as it's moving towards the block of transformers. So this is how an LLM essentially generates a richer representation of the entire sentence. And the final thing that matters is actually the uh representation of the last token in this uh vector. Now, once the input tokens are passing through this blocks of transformers in a series, what does it actually mean and how does it actually use this information to predict the next word? So as we said, like once it extracts the token representation for

**[10:39](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=639s)**

the last token, it takes that and then it also takes all of your English dictionary or like whatever language this model was trained on and then maps this uh into a matrix multiplication and turns that into probabilities of what could be the next word. So it's going to essentially rank the entire vocabulary and picks the word which has the highest probability. So in this case, for example, refund is the one that has like 62% and that is the one that's going to be picked as the next word. So up until now, we have seen the word uh full and

**[11:09](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=669s)**

the next word is going to be refund. So this is how LLMs are essentially uh predicting or like uh choosing the next word that is coming into the output. And then the whole process gets repeated again with the new word in back in the input. And as we discussed, uh it's going to like predict one word at a time. Now, you might have heard of this term called temperature when it is coming to large language models. Uh what temperature does essentially is to decide what word actually gets picked through the list of probabilities. So let's say from the previous step, we have this list of words with different

**[11:39](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=699s)**

probabilities. If you have a lower temperature, it means that it is picking the word, the next word with more determinism, which means it is always going to pick the word which is actually having the highest probability. And uh this is repeatable across multiple runs. If you set the temperature to higher, it is going to slightly randomize this so that you're getting uh words that are not always the first, but also could be the second or the third based on the number of runs. So increasing the temperature kind of increases the creativity of the model and uh make sure

**[12:09](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=729s)**

that it generates uh slightly different outputs for the same input across multiple Now, so far we've learned how text is essentially transformed into tokens. We've learned what attention means, what transformer means, and how all of these are built inside an LLM so that it helps the LLM to enable it enables the LLM to essentially predict the next word. We also understood why an LLM is built uh on top of like multiple blocks of transformers rather than a single transformer, and we've also understand how it exactly predicts the next word. Now, we will actually try to understand

**[12:40](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=760s)**

how the LLM is actually trained. Now, as we are talking about uh input tokens passing through this transformer blocks, the transformer blocks or the neural networks are nothing but a series of numbers or parameters which are essentially contributing to understanding what word gets picked next. So, the parameters the the large language models have billions if not trillions of parameters and nobody is going to actually tune these parameters by hand. So, the parameters are actually trained by going through the process of training and understanding how the models are trained is the next step. So, the large language model training

**[13:11](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=791s)**

happens in three phases. The first phase is actually the pre-training phase where it's going to learn the vocabulary or the language and it is trained over large tons and tons of text and web scale data. When we say web scale data, it is like trillions of tokens. This can be web articles, internet, the whole of internet, books, articles and stuff like that. And all of this is essentially trained teaching the model how the language actually is constructed. And then the second phase is actually the supervised fine tuning where we are actually providing supervised supervised

**[13:42](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=822s)**

data. So, we are showing the model examples of what good looks like, how does a question needs to be answered, and we're training the model on uh thousands of these to get a better representation. And in the third phase is what we call as RLHF, which is reinforcement learning with human feedback. And RLHF exactly is what inculcates the human feedback or like the judgment into deciding what is good and uh which kind of answers are good across a series of options. Let's look into each of this step in detail. So, in the first phase in the pre in the

**[14:12](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=852s)**

pre-training, uh what the model is trying to do to get a representation of the language. So, in this point of time, the model is starting with an arbitrary set of weights and uh the task that is given to the LLM is taking a sentence and masking the final word and asking the LLM to predict it. For example, in our case, if you are saying that if your flight is canceled, you are entitled to a and then you leave a blank over there and when you pass it to the LLM, you want to make sure that it's actually predicting the words refund, voucher or

**[14:43](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=883s)**

all the plausible words over there. And this is how you are training the LLM to learn the language. So, you are training the LLM to uh understand what comes next given a series of sentence and you're essentially not asking it to, you know, answer a question or anything. It is just trying to teach how in this example, like how English works. If it actually ends up predicting a different word, you then uh adjust the weights or the parameters that we talked about so that it actually predicts the weights that are actually required. And all of this is done through a mechanism called back propagation. And at the end of the

**[15:13](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=913s)**

pre-training, you will have a model that is able to predict the uh next uh word or like a next token in a language in a more deterministic or like a more uh correct manner. And once you take this and now if you uh take it to the phase two, which is actually supervised fine tuning, uh this is where you, for example, uh give it a sentence asking, how do I get a refund? And if you take the pre-trained model, which is like the base model that you got after phase one, it's going to generate uh most plausible tokens. It's not going to answer the question, but it's going to answer add something like, how do I change my seat

**[15:44](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=944s)**

or how do I get additional refund and things like that. But that is not what you need. You want to actually show the model how do you answer a certain question. This is where supervised uh training examples come into the picture where you have a set uh thousands or if not tens of thousands of questions and answers, which is showing the model how an ideal answer looks like. And then you want to train the model to be able to produce an answer which is similar or closer to the answers that it has seen. And this process actually is going to adjust more weights and tune uh more of

**[16:15](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=975s)**

the parameters in the model to align and make that it is producing this kind of output afterward. And once we have the phase two completed, we are able to get a model which is essentially trying to answer a question in a certain manner. Now, it is not guaranteed that the model is going to answer it in always the same way. And even if it answers it in a deterministic manner, we want to be able to answer it in a more human-friendly manner. And this is where the third phase, the RLHF actually comes into the picture. And this is where the model

**[16:45](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1005s)**

trains or is it rewarded to answer it in a way that the human actually likes. And this is where humans actually provide explicit feedback in terms of like the ask the model to generate answers in three different ways, grading which is the right set of answer that they like. And the model is trained to give more weight to the answers that the humans preferred. And this is the RLHF phase where the model is essentially trained to behave or like answer more like the human by mimicking the human preferences. And at the end of this, you

**[17:15](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1035s)**

are actually having like the param more number of parameters that are tuned and nudged towards higher scoring answers as per the human preferences. Now, once all of this is done, this is how you will get a large language model which is going to answer a question by generating output tokens in the mechanism that we talked about. Now, there is another step after this, which is the way researchers call as a reasoning model. So if you take the model that it has been trained until the three steps now, and if you ask a question, for example, saying credit is 120% of $420. So how much is

**[17:47](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1067s)**

that? So if for the model to answer a question like this, it can just answer based on some tokens that it has, but it can also actually think about this by breaking down the problem into like smaller step and then finally answering the question. So this is exactly how reasoning models work. So the reasoning models don't directly generate the answer, but they actually think and generate a trace where it the model is forced to write down its reasoning into in in series of like, you know, English tokens or sentences and break down the

**[18:17](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1097s)**

problem. So here the reasoning tokens could be 120% means So then I'll need to multiply 1.2 with 420 and that is going to give me 504. And the model is going to take this reasoning trace along with the input and then finally use all of this as the input for the transformer and generate the final answer, which is saying that's 504. So you can see that the model has broken down the representation or like the input that you have provided into like a better context and that helps it solve the problem better. So this is what reasoning models are and this is

**[18:48](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1128s)**

how it works. Now you might have heard of this thing called reasoning effort, which is specific to reasoning models and you've used like say if you use GPT models or Claude models, there's a reasoning effort low, medium, high, extra high and things like that. And that essentially belongs to how much of a reasoning that the model is forced to actually generate before it actually generates the answer. So think of like using a lower effort, then the model is going to only generate something like 1.2 into 420 and that is going to give you 504.

**[19:18](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1158s)**

Whereas if you're asking to use a higher effort, that is when the model is going to break it down into much larger text like here. And that much larger text is then going to be passed along with the input to generate the final output. So why would you use a higher reasoning effort? A higher reasoning effort is useful if you want to break a really complex problem into smaller steps so that the model is actually reasoning through like we humans do and understand how to break down the problem into smaller steps and then actually solve the problem. So this is where reasoning

**[19:48](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1188s)**

setting the reasoning effort is actually useful. And if you are wondering where do these reasoning tokens go, they also are treated and generated like the output tokens, which means they are generated token by token and then sent back to the model along with the input to generate the next token. So this is how reasoning models actually work. So so far we've learned about the different phases of training. We've learned about pre-training, we've learned about post-training in terms of supervised fine-tuning RLHF. And we also learned about how reasoning models are different

**[20:18](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1218s)**

from a regular model. Now let's look into different kinds of things that you should be familiar uh when you are going to build applications on top of this LLM. And all of this is going to build about uh on top of the things that we've discussed so far. So the first thing that you need to be aware of is something called a knowledge cutoff. As you have mentioned uh during the pre-training, post-training phases, the model is exposed through lots and lots of data, but it is exposed through a static snapshot, which means a model is trained uh say here at like 2024 and then all the training process is done through

**[20:49](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1249s)**

weeks and months of work and then the model is released. But the model is trained on a snapshot of data that is older. So it does not have any um knowledge or like information about the current world events. So if you ask a question, for example, who is the uh president of the United States, it's going to answer based on the uh information that it was given during the training phase. And this is what we mean by knowledge cutoff. And this is important to understand the kind of applications that you're building with the uh LLMs and what kind of additional information that you need to give to the model to be able to get the right

**[21:19](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1279s)**

answer. And that is very extremely important when building AI application. And the second thing is what exactly goes into the context of the model. So when we say context, context is like the series or the list of input tokens that you're actually sending to the LLM. And all of these tokens uh are like the sentences is essentially going to get tokenized like we discussed earlier and sent to the model. Typically a context uh comprises of many things. The important things that you need to be aware of is the system prompt. A system prompt is essentially telling the app or like the model on what its uh duties are

**[21:51](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1311s)**

like what its behavior is supposed to be like. And then uh you also pass in all the earlier messages in the context and you also pass in any kind of additional documents or something like that that are useful to answer the question and then the uh final message from the user. So all of this uh typically go into the context and then that helps the model to generate the final reply. And why do we uh stress on this? Because the models are actually trained or to be stateless, which means once you have sent a bunch of input tokens and the model has generated output tokens, it forgets

**[22:22](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1342s)**

exactly about who have actually sent information to this model. So whenever you are building applications, you need to resend the whole information again in order to be able to continue giving the model the context. And that is how actually the context window keeps getting filled. Now we've kind of understood what is a context window, but we also need to understand why is this context window limited? And when we talk about context limits of 256,000 or 1 million context window, why is it actually limited and why cannot why can

**[22:52](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1372s)**

I not have like an unlimited context window? The main reason is that the attention mechanism that we have looked at is something that grows exponentially. For example, if you are passing just four tokens at a time, the fourth token is dependent on the first three tokens and the third token is dependent on the first two. So you can see that it's an n squared number of attention mechanisms that you need to be computing. And now if you make it like say eight tokens, then you would be like looking at 36 checks that you are actually making through this process to

**[23:23](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1403s)**

understand what word is dependent on like what prior words. So because of this like exponential scaling, it is not [clears throat] possible and it becomes like really expensive to kind of increase this attention to like a larger context window. And also when you are building these kind of systems, the tokens as they are progressing through the transformer block need to be held in memory and the memory gets filled up very fast, which is also a reason why you do not have like an infinitely long context window. So basically when a model is said to be trained on a particular context window, it is only

**[23:53](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1433s)**

going to look at that number of tokens and anything that is passed more than that is going to be get rejected by the model. For example, if you look at Inkling model from Thinking Machines that has a million context window, which means you have a million tokens that you can actually fill in to get a reasonable answer from the LLM. But if it exceeds that, you will not be able to use the model. Another thing that you need to be aware of is the pricing mechanism of input tokens and output tokens. So if you open any pricing mechanism of any provider like OpenAI, Anthropic, you

**[24:24](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1464s)**

would see different pricing for inputs, output tokens. And typically output tokens are priced at an order of magnitude higher than the input tokens. You might have seen this or you are hearing this for the first time, but now you are actually able to understand why this is the case. Uh like we discussed about the transformers, all the input tokens can be read in parallel by the transformers in one go, whereas the output tokens are actually generated sequentially, which means for each output tokens, you need to do another pass through the model, which means you have to doing like a you are doing a lot

**[24:54](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1494s)**

of computations using the GPUs, which is why producing output tokens is much more expensive than actually giving more context. So this is why input tokens and output tokens are priced differently and this becomes crucial in understanding how your application is going to be charged uh when you're using this model. And finally, and very important thing to understand is different kinds of models that are available in the industry and how all of this fit together. So as we said, a model is essentially a list of parameters and uh parameters are essentially uh numbers that are exposed

**[25:24](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1524s)**

to the. So uh models typically fall into three larger categories. The first is closed models. So these are the models from uh OpenAI, Anthropic, the Claude and the GPT models and Gemini models and stuff like that, where everything is hidden behind an API. So you don't have exposure to what are the weights or the parameters. You don't have exposure to what information this was trained on and how this is actually evaluated. All you can is send an request to an API and get the answer back. And these are the uh closed source models. And then we have like open weight models. And open weight

**[25:55](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1555s)**

models are the models whose weights are uh available in the open source, uh which means you can actually download this model and run it on your laptop and if it is small enough or you can run it on a GPU cluster. And open weight models are only actually giving you the final set of parameters, which means the model weights, but it is not actually divulging any information about how this model was trained or what kind of data was used through the post training, pre-training phase and what kind of data sets uh were used were used for RLHF. So these kind of models are actually useful to still have control in terms of

**[26:27](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1587s)**

hosting this, but you still have no control about what data went into this. And then there is like a third set of models called fully open model. And these are the models where which are essentially publicized by the companies, both in terms of the parameters of the model, as well as like the complete training data sets, both for the pre-training and the post-training phase. Um for example, uh NVIDIA Nemotron, Hugging Face Small, all of these kind of models actually fall into this open uh fully open models. So it's important to understand uh these different categories of model and depending on the kind of customization

**[26:58](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1618s)**

that you will be needing to do for your application, you would like to choose uh which kind of model to pick pick for your application. Now, we've discussed in a great detail about what these LLMs are and how do they function internally. But uh if you look at a ChatGPT, now is ChatGPT a model or is it an application? So when we take an LLM, um a ChatGPT as an application is not just directly sending the information to the LLM. There's a lot of parameters or a lot of uh components that are sit around this model that are actually building this

**[27:29](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1649s)**

and transforming it into an application. So a ChatGPT is an application that is built with the GPT model, which is a large language model at the heart of it, but there are many components around it. Uh we have like a system prompt, you have a memory, you have a bunch of tools that the model can use to take actions, and you also have like an interface through which the model is communicating to the user. And all of this uh form together is going to build an application like what ChatGPT is. And this is how uh customers typically build agentic AI applications. So we are going to uh dive deeper into each of these

**[28:00](https://www.youtube.com/watch?v=B9m1T-ewQyE&t=1680s)**

aspects in the coming uh coming weeks in the coming videos. Awesome. So this is all we have for uh this lecture. So we have learned a great deal about how LLMs work internally and then how are different LLMs trained. And when you look at an LLM now, you will be able to understand what kind of model it is and what is an LLM doing when it is saying thinking or like, you know, reasoning traces, context windows, token costs and everything. And you are now equipped to dive deeper into the further aspects of like AI application building. Thank you.
