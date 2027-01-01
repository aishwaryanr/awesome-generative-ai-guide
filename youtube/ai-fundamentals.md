# AI fundamentals through 5 eras

**Watch:** [AI was HARD Until I Learned these Fundamentals | AI System Design Course #1](https://www.youtube.com/watch?v=q3MnMQ8ttLY)

**Published:** December 28, 2026

**Published YouTube description:** [Read the full description](descriptions/ai-fundamentals.txt)

“My flight AI42 was canceled. What are my options?” Start with that one [support ticket](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=131s). Someone has to understand it, route it to the right team, write a reply, and possibly issue a refund. Which parts could you automate at each stage in the history of AI?

## One ticket, 5 approaches

| Start | Approach | How it changes the support system |
|---|---|---|
| [03:34](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=214s) | Rule-based AI | Write a rule to route a message when it contains a cancellation keyword. What if the passenger phrases it differently? |
| [05:51](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=351s) | Machine learning | Train a classifier on labeled tickets. At inference time, use the learned weights to predict the category of a new ticket. |
| [14:36](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=876s) | Deep learning | Let a neural network learn features from examples. Compare how different architectures connect the neurons. |
| [20:07](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1207s) | Generative AI | Give the model the passenger’s message and the airline’s policy so it can draft a reply. |
| [23:00](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1380s) | Agentic AI | Connect the model to tools so it can look up a booking and act within the airline’s rules. |

At [26:47](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1607s), trace the request again. Where would you still want a rule, even if you had a model capable of handling the entire conversation?

## Resources

- [AI System Design Bootcamp](ai-system-design-bootcamp.md) · [Quizzes and assignments](https://education.levelup-labs.ai/bootcamp)
- [Lecture 2 on how LLMs work](how-llms-work.md) follows the same passenger’s question through a transformer.
- [AI foundations reading list](../topics/foundations.md)
- [Customer support agent with runnable code](../interview_prep/system-design/customer-support-agent/README.md) applies the design to an e-commerce support team.

## Transcript

_Full English auto-captions from the published video, lightly cleaned for names and technical terms. Each timestamp opens the video at that point._

**[00:00](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=0s)**

Imagine you're building a house, right? You spend on the best interiors, the nicest furniture, and maybe because you're feeling fancy, you also decide that it should have 20 floors, but you never build the pillars to hold those 20 floors. Sooner or later, it's going to crack right now. That's exactly what a lot of people are doing with AI right now. They're learning the fanciest things like agents, RAG, MCP, multi- aent systems, and all of that. But underneath all of that are the foundations of AI, and most people never learn them properly. So every time they learn a new term or something new comes

**[00:31](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=31s)**

up, they're entirely confused and it really feels like you're drinking from a fire hose. Which is exactly why we made this complete AI 101 lecture on the last 70 years of AI. We'll start from when the term artificial intelligence was coined first about 70 years ago and go all the way to understanding agentic AI today. And along the way, you'll end up building all of these pillars so that you're not confused ever again. And by the end of this video, you should have a deep understanding of terms like machine learning, AI models, training, inference, weights, parameters all the

**[01:03](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=63s)**

way up until agenti. And don't worry, we're not going to be making it like the other videos which are just throwing terms and make it even more confusing for you. We'll build one concept at a time in a beginner friendly way so that when you start building real world AI systems, you'll have very clear foundations. And if you're new here, this is the very first lecture of our free AI system design boot camp. goal for us in this boot camp is to help you build strong foundations and become AI job ready in 2027. We are releasing lectures twice a week until January 20th. And this is our very

**[01:34](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=94s)**

first lecture, so you're pretty much early into this. There are also hands-on assignments, quizzes, and curated resources that you can use once you sign up on our learning portal. Also remember that finishing all the quizzes gives you a certificate. It's taught by my co-founder Kiriti and I and we are drawing about 10 plus years of our experience working at companies like AWS, Google, OpenAI into this boot camp to make sure that everybody is AI job ready and they get quality education. So feel free to use the link in the description to sign up on our learning portal and also subscribe on this

**[02:05](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=125s)**

channel so that you can receive updates to all of the lectures that are releasing in the next few weeks. To start our journey of understanding AI, I'm going to take the example of an airline customer support. Now this is a real world example and we're going to see how different waves in AI can help make this entire system much better and can automate parts of it. Now this is just a fun example that we can follow along so that you're not buried in a bunch of terms that you don't understand. Now, the problem that we have is an airline customer support, and the idea here is that there are different customers who might come up with things like, "Oh, my flight was

**[02:35](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=155s)**

cancelled," or "I need to add baggage," and things like that. And the task for us is to make sure that we give our customer resolution as quickly as possible, and remember that whenever you're building a system like this, there are multiple parts to it. Now even if you're not building a system if there were people who are trying to handle this then imagine what are the different steps that are needed. Let's say a customer message comes in and the customer message says something like my flight AI42 was cancelled just a random flight number and what are my options? What would a human do in this case? The first

**[03:05](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=185s)**

step would be to probably read what the message is coming and then direct it to the right team in order to handle it. If it's a refund, maybe go to the refunds team. If it's about baggage claim, go to the baggage team. And the third step would be to write a reply for the customer. And the fourth step would be to probably also perform some other action. for instance issue a refund or update something in the database or something like that. Now in order to understand how we can automate different parts of the system using different eras of AI we'll go step by step and understand these definitions. Let's

**[03:35](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=215s)**

start with the first era of artificial intelligence which are rulebased system. Now remember that 1956 was the first time when even the term artificial intelligence was invented. It was the first time it was coined. And what artificial intelligence meant back in 1956 is very different than what it meant today. Which is why we're trying to understand how the field converge. And back then when the term was coined, it was very vague in the sense that it was defined as just a field in computer science which was focused on creating systems that essentially performed tasks

**[04:05](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=245s)**

that would require human intelligence. And that was the term that was coined. And the first era of artificial intelligence is this whole idea of rule-based systems. and rule based systems got a lot of momentum back in 1970s and 1980s because that's where computers started getting a lot more adoption. So if we go back to our airline example and we want to try and understand what would an AI system do in the 1970s and ' 80s when AI just meant rule-based systems, it would essentially do something like this. The idea was that if there's a customer message that says, you know, my flight was canceled, what are my options? The

**[04:36](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=276s)**

only thing you could ask an AI system to do would be to just write a bunch of rules in the form of code so that it can go to the right department. Remember that we said there are multiple steps to offering the customer a resolution and AI back in 1970s or 80s could do only a small part of that and the way that was written was by writing code which would send it to the right department by using keyword-based matching. So you could automate a small part of the entire operation. For instance, that was the first example, the refunds example. If there was an other customer message that

**[05:06](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=306s)**

said something like, "Can I move my flight to Friday?" Then it had to go to the rebooking department. And let's say there is a third customer who says something like, "My bag never arrived in Boston." That could go to the baggage department. Now, instead of the humans handling each part of this process, you could deploy computer systems, which are your very first era of artificial intelligence systems in order to just route to the correct department. And essentially what you're doing in order to make this happen is just write a bunch of rules in the form of code. And remember how naive this is. Whenever there is a new kind of message that's

**[05:36](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=336s)**

come up, you have to specifically go change your code in order to make sure that this message can be routed to the right department. But also remember that we're talking about the 1970s or ' 80s where we're still understanding computers and we're still building software systems. Which brings us to the next era of artificial intelligence and also a specific type of artificial intelligence which is called as machine learning. And all through this video, we'll be using this funnel to explain the different eras of artificial intelligence for the only reason that artificial intelligence was a vague term when it was introduced. But then as we

**[06:06](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=366s)**

go deeper in the funnel, it talks about different technologies that were introduced through these years in order to bring AI to the position that it is in today. So the second era which is a category of artificial intelligence is called machine learning. Now machine learning refers to comes a class of computer systems where these systems learn from data instead of explicitly being programmed or explicitly writing rules. And like I said, this was popular in the 1990s and 2000s and it was used even until the 2010s. And the and the

**[06:36](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=396s)**

way this would work for our airline example, for instance, was that you would collect a bunch of example inputs from customers and a bunch of example labels. For instance, is this message related to refunds? is related to rebooking and all of that and feed that into what we call as a machine learning model so that the model can pick up patterns from these inputs and labor and give you the right predictions. So we're kind of going one step further from where we had a bunch of rules being written in code to building an algorithm that can look at a bunch of inputs and

**[07:07](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=427s)**

outputs identify how to predict on new data. And this whole idea of taking certain inputs and predicting outputs and adapting itself is what we call as training. If you put it in the most simplest form, a machine learning model is essentially a program that is trained on data to recognize a certain set of patterns. And that entire process where the model learns from patterns is called as training. And remember that whenever you're training a machine learning model, it writes rules for itself and they're mostly human unreadable. Whenever we write code, we understand

**[07:38](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=458s)**

each piece of that code. However, in a machine learning model, you just give the input, you give the expected output. And the machine learning model has an algorithm which writes a set of rules for itself, which to us humans just look like a bunch of numbers. But the model can understand and interpret these representations. And these representations that it learns over time, they are called as parameters. I know we're introducing quite a few terms here, but stick along. It will make sense when we build up the whole story. And we have a bunch of resources on our learning portal as well in case you want a more visual representation. All of

**[08:09](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=489s)**

this is a bit of theory that will be super helpful if you understand even 50 to 60% of it when we start talking about agentic. So just to recap, how a machine learning model learns is using three steps. One is to predict the output by taking an example input. Then it compares that output to the original output or the correct output and then adapts or builds rules for itself or in machine learning terms that's called as adjusting its parameters in order to come up with the final response. That process is called as training. Now one

**[08:39](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=519s)**

more thing that you need to know here is this whole idea of features. Now, if you come from a machine learning background, you probably know that feature engineering was the coolest thing even before prompt engineering or context engineering and all of that happened. Now, features are essentially the patterns that these models actually look at while making decisions. Now, let's say we have this same customer example and this time we have a message that says something like my flight was cancelled and nobody told me it's unbelievable. I paid $420. What are my options? Let's say there's a message something like that. Now the model has to figure out what words and what kind

**[09:10](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=550s)**

of things to pay attention to in order to make a certain prediction. For instance, maybe the word cancelled is one of the feature that it has to focus on. Or maybe the word refund is another feature it has to focus on. Or just the fact that this entire sentence has ex exclamation marks is also something that's super important. Now this is a word that you need to remember which is the specific things a model looks at in an input especially in early machine learning models was called as features and feature engineering essentially was this whole idea of choosing and building

**[09:41](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=581s)**

features. So, the previous era of machine learning engineers were supposed to be choosing and building features by hand so that machine learning models could identify which of these patterns to focus on, and that was previously called as feature engineering and. Today, feature engineering is not very relevant, and we'll understand why because the newer set of models that we talk about can feature engineer themselves, but this is some piece of information that you want to keep in your mind. So in early machine learning models, what would essentially happen is that humans would decide on what features the machine learning model has

**[10:12](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=612s)**

to focus on. The machine learning model during the training process would understand how much weight or how much attention to give to each of these features and it would save those rules for itself and then apply it later when it had to work on a new unseen example. For instance, in the example that we took now, it's possible that we have a feature about whether the word cancelled exist and whether the word refund exists. And both of them should be weighed much more than just having an exclamation mark because probably that's not very important to decide if it belongs to a particular category like

**[10:43](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=643s)**

the customer message belongs to a particular decision category. Now remember, we're introducing a new term here which is weight. Weight essentially is how much a particular feature matters or how much attention to give to a particular feature. And remember we spoke about another word in machine learning models called parameters which are the numbers the model learns from examples or the rules that it writes for itself or the knobs of a machine learning model are called as parameters. And this whole idea of training is that we update the parameters based on what we see in the input data and the correct outputs. And if you're wondering what

**[11:14](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=674s)**

does a model look like? Is it a piece of code? What is it? A model essentially is a file. You can pretty much open up a model file and kind of understand what is there. And it's mostly a bunch of numbers that are put together. It's human unreadable and it's codified in a way that's not very understandable. And depending on the type of machine learning model, there different kind of algorithms and different kind of machine learning models. Depending on that, how they store information in that file really differs. However, whenever you need to do a new prediction, it's loaded up onto your computer and it performs a bunch of computations based on how the

**[11:44](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=704s)**

algorithm is configured and you get the final response. Now, you might have heard of another word in this whole process which is called as inference. Inference is the process of using a model without changing its parameters. Remember in training what happens is that we take inputs. We also know what the expected output should be and then the model basically changes its parameter so that it can get closer to the expected output. However, in inference, it doesn't know what the expected output should be. It's almost like taking something that's already well configured and just using it and

**[12:14](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=734s)**

not changing anything about the model. That's the whole game of inference. For instance, in our airline example, we can take historical examples of inputs and the correct outputs, train the model on those examples and finally run it on new customer examples where we don't know the expected output where you know something like in production where you're seeing new data points. Now, all of this is seeming like too many words. I want to give you a quick super simple analogy to understand all of these terms. Think of something like your grandmother's favorite recipe. Your grandmother probably does not know what the recipe is. She cannot give you exact

**[12:45](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=765s)**

proportions of how to actually build that recipe. However, if you make her taste the dish, she's able to tell you whether it's the right recipe or not. Now, here the recipe card is the model, which essentially is a blank sheet that doesn't understand anything. Now, the whole process of training is actually making the dish, having your grandma taste it, your grandma gives feedback, and then based on that feedback, you keep updating the recipe. You start off with probably a untrained model which is basically a recipe that you anticipate and every time you train the model which

**[13:16](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=796s)**

means you write your recipe your grandmother can taste it which means she gives you the right expected output and you go and change the recipe. That whole process is called as training. What happens in inference though is you're feeding that dish to other people who cannot tell you if it's grandma's recipe but then you've already fixed your recipe at that point. That is the whole process of inference where you're not changing the recipe card or the model itself. You're just testing it. And if you come from a machine learning background, you probably know that there are different kinds of machine learning models. If you don't, it's totally fine. You don't have to feel overwhelmed. But

**[13:46](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=826s)**

all of these early machine learning models are also doing some form of feature transformation where they take in inputs and give out predict. For instance, a very common machine learning algorithm that was used much before LLMs were a thing is this idea of linear regression where the algorithm multiplies each feature by a learned weight and then adds them up. There's also something called as logistic regression which pretty much does the same thing but then squeezes the final output into a probability distribution. There's also an algorithm called as decision trees where a decision tree

**[14:18](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=858s)**

literally a decision tree is drawn around that feature at a time. If you want to learn more about early machine learning models, we have a bunch of resources on our portal but for now you can just get the highle idea. Now that's the second era which is machine learning. Remember we're going down the funnel and trying to understand more specific kind of algorithms and how the space of AI has changed over time. Now so far in the machine learning era what's happening is that a person builds different features or patterns and the model is supposed to learn parameters to weigh these features or patterns. How however the third era of artificial

**[14:48](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=888s)**

intelligence is called neural network era which is essentially a specific kind of machine learning model or a specific kind of machine learning algorithm which was inspired by the structure of the brain by the human brain. So it is still a machine learning algorithm, but it is a kind of machine learning algorithm which kind of truly changed the game in this space. And the whole field of deep learning emerged after neural networks became a thing, which is essentially neural networks that had multiple layers, and that's why it was called as deep learning. We'll talk a bit about what each of these mean. Now

**[15:18](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=918s)**

remember that the word neural networks was coined sometime in the 1950s and however it really picked up steam only in the 2012 and maybe 17 and 18 was exactly when there was a deep learning boom. Now the simple idea that neural networks borrow from biology from neurology is the fact that is literally how our brain neurons work. We as humans consume information probably you're looking at this video now or you're reading something. We process all of that information into our neurons and they are layers and layers of our neurons and they're connected in

**[15:48](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=948s)**

different ways in order to give signal to our brain and these connections can differ depending on who is watching it. Maybe two different people who are watching this might interpret information in a very different way and that is pretty much because of how the neurons are connected with each other which is the same idea that neural networks also borrow and they try to build in an artificial way. So pretty much, an artificial neuron copies the same idea with numbers which, it with numbers which, is it weighs in the inputs, adds them up, and also decides

**[16:18](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=978s)**

how much of these inputs to fire. And under the hood, it's pretty much using simple linear algebra, but I won't be going too deep into it because I don't want to overwhelm you. And again, remember that a neural network is essentially a bunch of different neurons that are connected with each other, and each of these connections have weights. And some terms you want to understand here is: in a neural network, we use the term "layer" to refer to a group of neurons that pretty much read the same inputs and the outputs get fed into the next layer. And neural network is essentially layers of such kind of

**[16:48](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1008s)**

neurons that are connected one after the other. And remember the definition of parameters here remains the same which is the numbers or the knobs or the rules that these models learn during training. And to give you a simple example, a neuron that I'm showing in this diagram which has three inputs and an output pretty much has three connections which means it has three parameters. However, the AI models that we use today have billions of parameters. GPT2 which was introduced I think in 2019 has somewhere around 1.5 billion

**[17:19](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1039s)**

parameters. GPT3 also has maybe about 175 billion parameters and the latest GPT models are also rumored to have trillions of parameters. So you can kind of imagine the amount of neural network or the size of the models that are being used today in comparison to what we discussed. That's the scale of how AI models work today. Remember that deep learning essentially refers to neural networks which are deep which have multiple layers. And the best part about deep learning or what it unlocked for a lot of machine learning systems is the fact that humans did not have to do feature

**[17:50](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1070s)**

engineering anymore. In machine learning, if you got a customer message the same exact if we had a message that said something like, "I want my money back for a particular flight "there had to be featured engineering done by hand to understand which of these features are important, and the model would update its weights in order to predict a certain category. However, in deep learning models, you could pretty much pass the input and the model itself will identify what kind of features it has to learn and finally decide the response.

**[18:20](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1100s)**

And which is why deep learning became way more interesting to researchers and engineers and also kind of paved the way for today's AI models. And again and again remember that even in deep learning systems or in neural network architectures there can be multiple kinds of architectures depending on how neurons connect with each other. What we use today commonly for our typical large language models or AI model is an architecture that is called as the transformer model. We'll talk much more in depth about the transformer model in our next lecture. Now remember that you

**[18:51](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1131s)**

don't need to understand all of this in absolute depth in order to work at the agentic AI layer. However, knowing some foundations and basics really helps you stand out from the people who are kind of learning at the superficial level. So neural networks can be of different kinds. Transformer is one kind of neural network where every input connects to everything after. There were also other kinds of neural networks much before this ChatGPT era which included things like fully connected neural networks where every neuron connects to every other neuron in the next layer.

**[19:22](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1162s)**

But there were also CNN's which were used for um vision kind of use cases where every neuron was connected only to a few of its neighbors and the same weights were used all the way across. There's also something called the RNN which is almost like a pre which is almost like a precursor to the transformer model where the same neurons are used at every step and each is also connected to itself in the next time step. Again, if all of this is confusing, you don't have to worry about it. Just remember that there can be different architectures based on how neurons are connected to each other. And that's what gave rise to our

**[19:53](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1193s)**

transformer model which is a very popular neural network architecture that is used for AI models today or that is used commonly for LLMs that we all use today. Okay. So far in all the eras that we were discussing all the machine learning models were very good at something that we call as classification which is given a particular input they could pick a class or pick a category of outputs. In our case we were talking about the airline example. If there was a particular customer message and machine learning model, the best it could do is to try to think of which

**[20:24](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1224s)**

category should this go to, whether it's refunds, whether it's rebooking, whether it's baggage and all of that, which is kind of cool. It automates quite a bit of our process. However, remember that when I spoke about how the entire process of customer resolution happens, it's not just about determining which department. After that, you'll also have to write a reply to the customer. that you'll have to perform actions and all of that which was what the next era of AI brought in which is the era of generative AI which are essentially a certain kind of AI models that can not just pick from categories but also

**[20:55](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1255s)**

generate information. If you really go deep down into the mechanics of how generative AI models work, they are also picking up from a fixed distribution. But here that distribution can be something like text which is the whole vocabulary of English. So every time a generative AI model generates text or images or audios, they're essentially generating word by word by predicting from a large vocabulary distribution. And essentially, if you go back to the funnel that we were discussing, we are in the next era, which is the generative AI era. And large language models are

**[21:26](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1286s)**

essentially one kind of generative AI models that generate text. Multimodel models are generative AI models that can generate images, um, videos, and all of that. The word multimodal just refers to multiple modalities. The most common ones are LM. So we'll just talk about them for now. And these models also go through the process of training, inference and all of that. Remember that we're working with the funnel which means that any concept we that we covered in the previous era also applies to the current era. Just that the new era brings in new set of features. Now

**[21:57](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1317s)**

whenever we're talking about generative AI models, I want you to remember two terms. One of them is prompt. The other is the content. Prom essentially is the request that's coming from a user that the model can look at and make a prediction. Context is everything that goes into the model. In our airline example, the prompt from the user can be something like my flight was canceled. What are my options? That's something just the user sees. However, context is everything that gets sent to the model by the application

**[22:27](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1347s)**

developer. Maybe around the application we have to build in something where we send out customer information or metadata about the customer and things like that. That is the context and that's where all of this notion of context engineering and all of that comes which we'll go much deeper into. However, I I want you to understand just these two terms. Prompt essentially is the input that a model sees and context is everything that is supplied for the call. And if you really think of it, prompt is a subset of the context that gets sent to the model. Now that we've gone through

**[22:57](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1377s)**

four eras, let's talk about the current era that we are in. It's called agentic AI. Now, agentic AI kind of fits narrower in that funnel. However, I wouldn't put it really in that funnel because it's not really a technology invention. Now, all of the other things that we spoke about like artificial intelligence, machine learning, neural networks, these were all foundational technology inventions. However, agentic AI is more of a application layer invention. You're still using generative AI models. There is no foundation model level invention but you're using it in a

**[23:27](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1407s)**

way that can help you perform tasks end to end. So if you were to give a highle definition of egentic AI systems these are essentially systems that give a generative model a particular goal. It also gives that model access to tools and a loop so that it can choose to take the next step until a task is done. Now how is the agent able to perform goals and tasks end to end as compared to generative AI models that are just you know text in text out or data in data out kind of systems. It's because of the software that you build around it. Which is why a lot of agentic AI, or learning

**[23:59](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1439s)**

agentic AI, is not about understanding the model inherently, but understanding how do you build a software layer around that model. Because agents, essentially, is a model plus harness, where the model is the generative AI model that we've spoken about and harness is essentially the software system that you build around that model in order to get things done. And that software system could be anything, like you know, instructions, like memory, tools, code, and all of this; all of which we'll talk about in a lot more depth. as we go through different lectures of that course. But this is what I want you to understand,

**[24:30](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1470s)**

which is: a lot of agents that you're talking to today, which may be chat, GPD ,codeex cloud, code, whatever it is, they contain not just the model, but an entire software layer that's built around them that's called the harness, which gives rise to today's modern agents that we're talking about. Now let's go back to our airline example. How would you solve it in an agent AI way is that when the customer comes in with, you know, a particular message, the agent can pretty much look up the booking, it can reply with a bunch of options. It can maybe also ask the customer to confirm the refund and issue

**[25:00](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1500s)**

the refund and tell the customer that it's done. So, it's basically owning all of the parts of the workflow as compared to the previous eras of AI where they were only solving bits and pieces of the workflow itself, which is because of this reason that it can accept goals and produce final outcomes. If you really go back to what we discussed in the very beginning where we said if I had an airline support system, these are the four things that a human would want to do. Each of these eras in AI actually automate bits and pieces of it with agentic AI able to automate the whole

**[25:32](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1532s)**

thing. Now let's say there's a customer message that says my flight was canceled. What are my options? Now, the machine learning era was able to read it and understand what the intention was, and it was also able to send it to the right team by using training predictions and all of that. Right, even rulebased systems era was able to do that. The right reply was possible only in the generative AI era because it was able to predict from a vocabulary distribution and generate language. But the fourth part, which is probably issuing a refund or going back and forth with the customer, can only be done in the

**[26:03](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1563s)**

agentic AI era because it's able to work with a bunch of tools tool; it is able to take a goal and come up with the final response. So, you're kind of seeing how the same request that was entirely needed to be handled by a human can be automated in different parts by using these different eras of AI all the way from our first era, which is rulebased systems, which could probably only read and send the ticket to the right department, all the way to agentic AI era, where the entire thing can be automated. That's kind of how far we have come today. And today you can

**[26:34](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1594s)**

pretty much build a support system like this where customers can get resolutions without waiting for a person. So this is everything that we've learned today. If you probably heard it in scattered formats, this video should have given you a much clearer picture. We have artificial intelligence which has gone through five eras in the past 70 years. The term was coined sometime in the 1950s. However, it's grown so much in the past few years and what artificial intelligence means has changed so much over time. We spoke about the first era which is about just writing rules

**[27:04](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1624s)**

through code. Then we spoke about the machine learning era where we have machine learning models that get trained to do classification or um you know to predict from categories. Then we have the neural networks and the deep learning era where you have these machine learning models that are inspired from the human brain and they do not need any feature engineering. They can pretty much do feature engineering on their own. And then we have the generative AI era which you know consists of our LLMs and all of those which are able to predict words which are able to generate responses in

**[27:35](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1655s)**

natural language. And finally the agentic AI era where using the same generative AI models but then you're connecting them to different tools and to your ecosystem so that they can finish tasks end to end. Now since this course is about the applied layer, we'll talk about generative AI and agentic AI in a lot more depth because this course is about agentic AI system design. However, having at least one lecture to explain, you know, how this field has moved over the past few years can give you a lot more intuition rather than jumping straight into generative AI and

**[28:06](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1686s)**

agent AI and all of that. Now that's about it for the first lecture. I know that if you're coming from a background where you don't know anything about machine learning, it might seem a little overwhelming. Which is why to make it much more easier for you, we have cured a bunch of resources. We have a quiz. We also have a hands-on project that will come in after our second lecture so that all of this settles in your mind. So don't worry if it feels a little overwhelming in the beginning. We will talk about the latest and greatest things in the next few lectures. I just want you to hang in there and put in the

**[28:36](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1716s)**

effort. you'll definitely start making a lot more sense of the future lectures. Having said that, thank you for staying on until here. In the next lecture, we'll talk a little bit about the large language models. Right now, we spoke about LLMs being one class of generative AI systems, but then they're the most popular class of a generative AI systems and understanding some fundamentals about large language models. At least at a high level, it's kind of required for you to build good AI applications and also to make good system design choices, which is why we'll talk about the LLM

**[29:06](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1746s)**

and how it works, about tokens, about transformer model, about context, context windows, different kinds of models like open source models, closed source models, and all of that in the next lecture. I hope you've been having fun so far. If you're taking part in our course and you're looking to get the certification, you need to be completing the quizzes. We will be releasing the quiz right after this lecture, so please go there, make sure that you revise all of and take the quiz. We also have a bunch of resources as well as cheat sheets as part of this lecture so that you can enrich your understanding. Make

**[29:36](https://www.youtube.com/watch?v=q3MnMQ8ttLY&t=1776s)**

sure you check them all out. Having said that, I'm really looking forward to see how many of you are doing the course and can get AI job ready in 2027. And we are super excited and on this mission to make 1 million people AI job ready through this course. So if you're enjoying it so far, please do subscribe, share it with people who are looking to get AI job ready in 2027 and continue to put effort in this course. I'm sure you will see the fruits of it. You just have to put in the work to make sure that you can get through this course. Thank you and all the very best.
