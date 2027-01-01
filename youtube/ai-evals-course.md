# AI Evals for Everyone, 2027 edition

**Watch:** [AI Evals: The Most Valuable Skill You Can Learn in 2027](https://www.youtube.com/watch?v=_4QZbz_W0_g)

**Published:** December 20, 2026

**Published YouTube description:** [Read the full description](descriptions/ai-evals-course.txt)

A model can score well on a benchmark and still make the wrong decision on your customer’s request. Pick one behavior you care about. Write down the input, what you expected the system to do, and what it actually did. You’ll use that example to build a check and decide what to monitor after launch.

## Follow the course

| Start | Lesson | Companion reading |
|---|---|---|
| [02:31](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=151s) | What should an eval check? | [What are AI evals?](../free_courses/ai_evals_for_everyone/chapters/01_wth_are_ai_evals.md) |
| [15:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=914s) | What does a leaderboard tell you about your product? | [Model and product evals](../free_courses/ai_evals_for_everyone/chapters/02_model_vs_product_evaluations.md) |
| [26:45](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1605s) | Compare expected behavior with actual output | [Evaluation framework](../free_courses/ai_evals_for_everyone/chapters/03_evaluation_building_blocks.md) |
| [37:48](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2268s) | Collect examples and look for recurring errors | [Reference datasets](../free_courses/ai_evals_for_everyone/chapters/04_building_reference_datasets.md) |
| [48:56](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2936s) | Choose human review, code checks, or an LLM judge | [Metrics and rubrics](../free_courses/ai_evals_for_everyone/chapters/05_building_evaluation_metrics.md) |
| [57:34](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3454s) | Decide what changes after launch | [Production challenges](../free_courses/ai_evals_for_everyone/chapters/06_production_challenge.md) |
| [1:08:43](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4123s) | Find failures in live traffic | [Monitoring strategies](../free_courses/ai_evals_for_everyone/chapters/07_production_monitoring_strategies.md) |
| [1:24:45](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5085s) | Turn failures into new test cases | [Evaluation process](../free_courses/ai_evals_for_everyone/chapters/08_evaluation_process.md) |
| [1:34:38](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5678s) | Check common assumptions about evals | [Misconceptions](../free_courses/ai_evals_for_everyone/chapters/09_common_misconceptions.md) |

## Hands-on lab

1. At [1:48:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6494s), follow a CrewAI agent run in [Arize Phoenix](https://arize.com/docs/phoenix) and inspect its traces.
2. At [1:54:16](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6856s), define what a judge should check and run the evaluation on the recorded traces.
3. At [1:59:51](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7191s), turn examples into a dataset and compare changes to the application in an experiment.

## Resources

- [Full written course](../free_courses/ai_evals_for_everyone/README.md) · [Glossary](../free_courses/ai_evals_for_everyone/chapters/10_glossary_of_terms.md)
- [QuickCart starter kit](ai-evals-starter-kit.md) for a shorter exercise with sample tickets, a rubric, and a judge prompt.
- [Certification quiz from the video](https://forms.gle/cY6xPKCn77hBT3rP9)

## Transcript

_Full English auto-captions from the published video, lightly cleaned for names and technical terms. Each timestamp opens the video at that point._

**[00:00](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=0s)**

AI evals are quickly becoming one of the most important skills [music] that separates good AI builders from everyone else. Several leaders, including the CPOs of OpenAI as well as Anthropic, have already called out how important they are. &gt;&gt; [music] &gt;&gt; And it's also one of the most common topics in interviews for any AI role. And naturally, [music] it's also one of the topics that there's the most amount of confusion around. However, there's not a single resource that explains evals to beginners [music] without overwhelming them. Now, that's exactly what we'll do in our free course, AI evals for everyone. We'll go from the

**[00:31](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=31s)**

basics of what evals mean all the way to how to design as well as implement good evals before and after production. If you've been following this channel for a while, you know that a while back, I made a video introducing AI evals and it got a lot of love from everyone, which is why we thought, why not go deeper and build a whole course and certification around it. My co-founder, Kiriti and I, who will be teaching this course, have each spent more than a decade building AI [music] at companies like OpenAI, Google, AWS, and Microsoft. And we've put all that knowledge and experience of

**[01:02](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=62s)**

building production [music] AI systems into a course that's both beginner friendly yet comprehensive. Now, this course has nine chapters. We'll start all the way from the basics by explaining what evals are, what different people mean when they say evals, and why models that can even be on top of the leaderboard [music] can still break your product. Then we'll learn about everything that you need to take something to production, a framework for what to measure, how to build your first reference data set, and how to choose and design [music] the right metric. And the most important

**[01:32](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=92s)**

part of this course is that we'll also be talking about what happens in production, for [music] instance, deploying, monitoring a live product, and also building a continuous improvement flywheel so that it keeps getting better. And we'll close out with the most common misconceptions about evals. Now, after these nine lecture chapters, [music] there's also a hands-on section where you learn how to put all of these concepts into action [music] using Arize Phoenix, which is a super popular open source observability framework which will make it 10x easier to build and deploy evals. And that part is directly taught by the [music] team

**[02:03](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=123s)**

at Arize. And by the end of this course, you'll understand the whole life cycle of evals from pre-deployment to deployment [music] all the way until production. And cherry on top, when you finish, if you take the free certification [music] quiz, you'll also get a certificate that you can share online and also with your potential employer. The link is in the description and the quiz should take you about 10 minutes. Feel free [music] to tag us so that we understand that you enjoyed the course. So let's get started with chapter one. All right, let's dive straight into our very first chapter in the course, which is what the hell are

**[02:33](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=153s)**

AI evals? This chapter should give you a lot more information on the terminology that we'll be using and also it will set a foundation for the rest of the concepts that we teach in the course. You've probably taken this course and you're listening to me right now because you have heard the term evals that being brought up in the context of AI products and being brought up so many times and everybody using it to mean very different things. There are all of these new companies that are saying that our experts are writing evals. Evals is the product moat or our product managers

**[03:04](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=184s)**

should be writing evals and all of this. And in your mind, maybe you associate this with things like LLM judges or um things like dashboards or AB testing and all of this, right? And the goal of this course is to give you a mind map to understand what evals mean, what everybody means when they're saying evals because sometimes they're just not aligned. And also to ignore the term itself and speak a bit about the process, which is the process of evaluation and building a good flywheel so that your AI products can improve over time, right? So we'll be taking

**[03:36](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=216s)**

more of a first principles approach. We won't be obsessing about the term itself and we won't be referring to specific tools or having very prescriptive ways of explaining it, but just give you an overview of if you have to build reliable AI products, what is the process that you should be putting together? This kind of goes back to why AI products are different than traditional software and why this entire area of evaluation has become so much more important. If you think of traditional software, think of something like booking.com or any other common website or a desktop application that

**[04:08](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=248s)**

you use. Most of the times the user actions are very limited and predictable, which means that if I have to make a booking for a hotel on a particular date, I'm generally trying to click on a bunch of buttons. I'm, you know, going through drop downs and things like that. So user actions are very limited. And then the output is also very well defined, right? If I click on something, the absolute next action would be for a web page to open up or for a transaction to complete and stuff like that. So generally there is a user input, there is a very predictable

**[04:39](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=279s)**

outcome and the process that leads to it is also code, which is very deterministic in nature. And in order to test this entire process, test this entire workflow and say whether it works end to end, our teams generally rely on unit tests, integration tests and all of that. And they work well as well because the core assumption here is if you've tested an input X, an action X and the system reliably produces an output Y or an action Y, it can do that every time a new user comes up, etc., right? So if you've tested something thoroughly

**[05:10](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=310s)**

before shipping the these input actions and output actions of a particular application, the kind of issues that you will see in production are very related to what you will see before production as well. So you can simulate that behavior beforehand, right? But with AI products, this kind of a core philosophy changes a bit more because the kind of user experience in AI products is that there is a natural language input or there is some free form input and there is this AI model, which is the core of

**[05:40](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=340s)**

your AI product, which is making a decision on what the output actions should be, etc., right? So there is a much larger surface area of how users could interact with the system. They could see a bunch of different things and it's impossible to predict upfront how they interact with the system. And the [snorts] process, which is the AI model that's generating the outcomes or the actions is also non-deterministic in nature. It's probabilistic in nature. And so [snorts] could come up with multiple different output types, right? So in traditional software, the input,

**[06:10](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=370s)**

the process and the output are relatively deterministic in nature. In AI products, the input, the the process, which is the AI model, which is generating the output and the output is also pretty non-deterministic because it's all guided by a probabilistic model, right? And that's why testing these systems becomes a little different than uh traditional software. So this is essentially a summary of what we discussed, which is AI breaks classical assumptions by having an unbounded input space. It's often

**[06:40](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=400s)**

ambiguous, it can be incomplete or unexpected and you you as a builder can no longer control how the user frames request. Obviously, there is a ton of amazing things that you can do with the user experience itself to constrain what the user is communicating. But really think of it, it's much larger surface area than traditional software, right? There could be text, there could be voice, images, video and all of these amazing things. And then there's a non-guaranteed output as well because models are highly sensitive to context. They're probabilistic in nature, small phrasing differences can change the

**[07:11](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=431s)**

output and things like that. That's the crux of why evaluation as an idea has picked up so much momentum in the past few uh years. So how do teams actually build with confidence given that we don't know how users might interact with the system and how the model, which is the crux of the AI system behaves, is to think of this framework, which is user behavior or user input, expected behavior or expected output and the system behavior or system response, right? So have this kind of an expectation table where you

**[07:41](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=461s)**

put together, oh, what is what what kind of uh queries might my user come up with and how should the expected response or action look like for that and currently how is my system behaving? These three items are super important in order for you to get started on the evaluation process. Seems simple, but we'll discuss a bit more on how this can get complicated as AI systems get more complicated. And again, I want to come back to this idea of the word evals causes a lot of confusion because it

**[08:12](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=492s)**

seems to be referring to multiple different things, right? Benchmarks, LLM judges, AB testing, production dashboards and all of that. And in this course, we'll cover all of those concepts, but as part of a process, not as independent terms, so that you can understand what the process of evaluation entails and not really get confused when someone throws the word around just like that, right? &gt;&gt; [snorts] &gt;&gt; Um there's although this concept that we will talk a little more deeply about in the next chapter, but essentially people

**[08:42](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=522s)**

tend to use the term evals for two different things, which adds to the confusion, which is model evals and product evals. Remember that in AI products, you have the model, which is almost like the brain of your product, and then you have a bunch of other things which makes the model work in your ecosystem, right? This could be tools that the model is calling or knowledge bases that the model is calling. And when I say tools, it could be just pieces of code or functions that the model is calling. For instance, if you're building a customer support agent, the model is the brain of

**[09:12](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=552s)**

that agent, but then it might be calling a bunch of databases in order to get customer information in order to answer their questions. It might also be looking up historical conversations and things like that, right? So in your ecosystem, the model kind of interacts with other tools and knowledge bases. So whenever someone says model evals, it generally refers to evaluations that frontier labs or independent researchers have conducted on data sets, right? So if you've heard of benchmarks or data

**[09:42](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=582s)**

sets like MMLU or if you've heard of independent benchmarks like LM Arena, these generally are telling you how well a model is performing for a given set of use cases that they have devised on their own. And they test things like reasoning, recall, coding, and all of these things, right? Which is super useful because it tells you how good these model companies are. For instance, when you are a when you are a product builder, you want to choose the right model for your system. You can look at

**[10:12](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=612s)**

these benchmarks to say, okay, OpenAI models maybe always perform well for writing content or Claude models perform really well for coding tasks and things like that. That gives you an idea, a general idea of where models are. So these are model evals or model benchmarks. We'll go a little deeper into what that means. [snorts] And then there are product evaluations or product evals, which is what we should be caring about as practitioners, right? This is basically how well does your product perform for a given use case

**[10:43](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=643s)**

under the given constraints, which are basically your tools, your knowledge bases, and all of those things, right? And we'll go much deeper into this, but just understand that evals can have product dimension to it and model dimension to it. As practitioners, you want to be caring much more about product evals than model evals. All right. This is some key terminology that you should keep in mind when we discuss concepts throughout this course. We've covered some of it, but we'll be going deeper into some of it in the next few chapters, right? Evaluation is

**[11:13](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=673s)**

basically the overall process of assessing how an AI system behaves, and it's not a single test, it's not a score, it's not a dashboard, it's the process. And that is the process that we'll be learning about in this course. A metric is basically a dimension that you measure on, right? Some examples could be correctness, helpfulness, tone of your AI system, and so on, right? And each metric basically answers the question of what aspect of quality or performance are we judging? Generally, people use the term evals to refer to

**[11:43](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=703s)**

metrics or to refer to the process or whatever. So that's why we're creating that distinction and telling you that evaluation is the process, metric is the dimension that you're measuring against. And rubric is the criteria that defines good or bad, right? For instance, if you have a metric called helpfulness, you need to have rubrics around what does a score of very good look like for a particular metric. So helpfulness as a metric is useless if you do not have criteria or a list of checkpoints to define what or bad looks

**[12:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=734s)**

like, right? So those are rubrics. And a benchmark is basically a data set of these metrics and rubrics with those metrics. This is a really nice example to show you what a metric, rubric and benchmark is. Metrics are things like correctness, helpfulness, safety, etc. Rubric is what defines those metrics or the criteria that define those metrics. For instance, helpfulness for a customer support agent could be something like directly addresses the customer specific question, provides clear actionable next steps and those kind of things, right?

**[12:45](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=765s)**

And benchmark is essentially a few test cases for each of these to say what the expected behavior would look like, right? Maybe um you have three different metrics and you have rubrics that explain each of these metrics and you have 50 test cases for these. So that's your benchmark or it is also called as a data set in traditional machine learning. So the key takeaways from chapter one are this, which is the term evals is quite overloaded. People mean very different things, so we'll try to reduce the usage of the term and give you more an overview of the process

**[13:16](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=796s)**

itself in order to make sure that your AI products are good, they perform well and they also improve over time. And the second takeaway is AI products are non-deterministic in nature, which is why the whole discipline of uh evaluation makes a lot of sense. And then the third takeaway is don't be obsessed with which model is performing the best on a particular leaderboard or or on a particular public benchmark. That is useful for you to narrow down or think about where the AI model space is

**[13:46](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=826s)**

headed or which frontier lab is the best at this point and those kind of things, but it's not super useful when you um build your products, right? Because especially because so many players are getting to a point of parity that it doesn't make sense for builders to obsess over model evals. So now you understand why AI evaluation is unavoidable. In the next chapter, we'll talk a bit about how this evaluation is actually done and we'll also go a little more deeper

**[14:16](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=856s)**

model evals and product evals so that it actually drives home the point that model evals are not super helpful for product builders. I hope you've been learning from this video so far. I want to take a minute to tell you about our completely free four-week AI system design bootcamp for anyone looking to get AI job ready in 2027. It's taught by my co-founder Kiriti and me, drawing on over a decade of our experience building real world AI systems at companies like OpenAI, Google, AWS and more. We'll start from the basics and work all the way up to building real world AI

**[14:47](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=887s)**

applications with weekly lectures, hands-on assignments, quizzes and also a certificate of completion. It starts on December 28, 2026. You can sign up through the link in the description and subscribe here on YouTube for lecture updates. We are on a mission to help 1 million people get AI job ready in 2027. That is why we're taking time out of our holiday break to teach this. Please sign up below and spread the word for anybody looking to upskill in AI for 2027. All right, welcome to chapter two, model versus product evaluations.

**[15:18](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=918s)**

We teased a bit about what model evals are and product evals are, but we didn't go deep into it. So this is the chapter where we go a little deep and kind of understand why the two are different and why we should be as builders caring about one over the other. When AI model companies, think of all of the popular companies, they start building their models, they want to test their models for general capabilities, right? Because once you have a model set up, you want to be telling users what the model is capable of. For instance, it could write

**[15:49](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=949s)**

code or it could be good at reasoning, it could answer general knowledge questions, solve math questions and things like that. So model companies need a way to evaluate or test the capabilities of these models, right? And that is what is called as a model eval, which is basically a set of benchmarks or data sets on which these model companies run their models in order to get a bunch of scores, right? Something like on an on MMLU, OpenAI's models, a particular model scored let's

**[16:20](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=980s)**

say 78% um on the accuracy or something like that. And there are also independent providers, for instance, LM Arena, which build their own benchmarks to judge the general capabilities of different models. And that's generally called as model evaluation. So what model evaluations tell you is how capable is this model compared to the others, right? And they are used for vendor marketing, for leaderboards, for research papers, etc. And having a shared benchmark is super

**[16:50](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1010s)**

useful. And again, remember by benchmark, it basically refers to a data set that contains an input and contains an expected output or an action, um and how the model here is performing against that, right? So it helps people understand how good models are and kind of track progress between different models, right? So it's essentially designed to assess what models can do in standardized conditions and not your specific business context. Some examples include MMLU, which tests knowledge across different academic

**[17:21](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1041s)**

subjects like elementary math, law, and those kind of things. There's something called HumanEval as well, which measures coding ability by testing whether models can write, you know, Python functions and things like that, right? There are also independent organizations that measure quality of models by creating their own benchmarks and not releasing it publicly so that model companies cannot look into this and optimize their models for it, right? One example is LM Arena that I've been talking about. Let's go check it out. So

**[17:54](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1074s)**

this is a um preview of how LM Arena looks like. It it is a leaderboard which shows which model is better at what. You could decide what kind of capabilities that you're looking for. It could be something like occupational, like you could check which models are the best for writing, literature, and language, and it will show you a ranking and also a score. This scoring mechanism is again determined based on tests that these organization does. And you could also look at like legal for legal use cases, which model is the best? And it turns

**[18:24](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1104s)**

out that it's Gemini 3 flash at the point currently. So this is an example of a particular benchmark for a model. But all of these benchmarks are objective and they're repeatable and they test the general capability, not for your specific needs or for how the model performs in your ecosystem, in your business context, right? So let's say you're building an AI system for insurance claim processing. It's very easy for me to go check up on something like LM arena to see, you know, for insurance or banking or financial

**[18:54](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1134s)**

purposes, which model is the best? Let's say we have two models. Model A says on a particular benchmark, I have, you know, 95% and model B kind of says on another benchmark for financial and insurance kind of use cases, I have 87% or something like that. So it's very easy for someone to say, okay, I'm going to pick up model A um for my particular use case and maybe at that point my evals are done, right? Because I know for a fact that model A is able to perform better on insurance kind of use cases. But generally this doesn't hold

**[19:24](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1164s)**

well because domain knowledge it is a very subjective thing and it might be specific to your company, which is you know, an insurance company that has quirks about how they deal with these claims. There are also different risk tolerance requirements that are required in your ecosystem. There's also real world messiness that can be added to this, right? So it's not enough if you just look up an existing benchmark in a particular domain and choose a model based on that and assume that your evals are done. Your evaluation process is done because some some independent

**[19:55](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1195s)**

provider or some benchmark has done it for you, because there's so much nuance and so much messiness in the real world data, especially business data. And that's why you cannot depend entirely on model evals. Maybe you can use it in order to narrow down on which models you want to play around with. Maybe you can start off with the top four or five models because all of them have, you know, good scores on insurance kind of use cases. But there would be a correlation definitely between the top models for these kind of use cases, that is not enough, right? This is an example

**[20:26](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1226s)**

to kind of say that real world context is far more complicated and let's say a customer support AI that scores well on helpfulness benchmarks still needs to handle a use case like, you know, let's say a customer is coming and saying, this is the third time I'm contacting you about my broken order and no one seems to care, right? If it gets this kind of a query, the AI must understand so much business context, right? For instance, it should identify the emotion, it should identify when to escalate depending on what company you are and how escalations work in the company. What is the policy that is

**[20:58](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1258s)**

generally used and also be managing expectations such that the brand voice of the company is reflected, right? If you have a customer support agent for something like amazon.com, maybe they're much more obsessed about customer experience, so escalation should happen much more quickly as compared to maybe some other company, acme.com or stuff like that, right? So the customer support agent really has to understand business context and it's not enough to just depend on a model evaluation and assume that your AI system will work end

**[21:29](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1289s)**

to end in your business context, right? And that's where we kind of say product evaluations matter quite a bit and the key question you're trying to answer with product evaluations is that does this system behave acceptably for our specific use case and for our queries or our inputs, right? And product evals essentially, they test how your system handles your specific user inputs, whether it follows your business rules, whether it escalates correctly when things are uncertain, and it also maintains the appropriate tone for your brand. These kind of dimensions, right?

**[21:59](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1319s)**

When you're part of a larger organization, all of this becomes much more important than just answering the query and getting to the point, right? It has to reflect what vision and policies are there in your company, right? And then you might go to very specific product evals like escalation accuracy, policy compliance or risk management and things like that. So you can't heavily rely on generic evals at that point. Let's say to get a very specific use case, for instance, legal document analysis. Let's say you're

**[22:30](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1350s)**

building an AI system that helps lawyers review contracts. Now you can go ahead with this in two approaches. One approach is to depend on model evaluation. You'll probably say that I'm going to look at a benchmark on which a model has been tested and that benchmark has a bunch of legal document analysis kind of use cases. I will check up the accuracy for that and I will use the model without building my own evals, right? But this is not enough because it's possible that even if a model scores a very high score on a

**[23:00](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1380s)**

standardized legal benchmark, it's not up to the point or it it's making very niche issues in your space, right? The second approach you can take is the product evaluation approach, which is you look at models which are good on standardized legal benchmarks, but you're not overly obsessed about picking picking the top one model. Depending on your business context, on your partnerships, on cost constraints that are there, you can pick up any one of the top models on that perform well on legal text and build your own evaluation, right? And what you want to test it on is probably your firm's

**[23:30](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1410s)**

actual contract types and identify and measure if it catches risk patterns that your lawyers care about, evaluate escalation on unusual or high risk terms, and you can also evaluate how much of time savings is being created because of this system and things like that, right? So essentially, you see how both are very different, which is if you just rely on model evals on standardized benchmarks or data sets, you're not really understanding the nuances of your product and your ecosystem and that's why it's very important to understand

**[24:00](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1440s)**

product evaluation, right? And this is what we call as a evaluation hierarchy, which is if you're building an AI product, this is how you should be thinking about it. One is for you to test out the model capability, right? There are all of these generic benchmarks you can go ahead and check how models are performing on these generic benchmarks and probably you can choose any one of the top five or top 10 and you won't go wrong. And you will also probably sometimes get ideas on domain specific benchmarks for instance, like the LM arena I was showing you, you can a set of top models in a specific

**[24:31](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1471s)**

domain and then you can think about, you know, production readiness. A lot of companies, for instance, in finance or in medical, etc are extremely concerned about guard rails, about safety of these models. So you want to be thinking a bit about that as well. [snorts] But four is where you'll spend a lot of your time on, which is I've chosen a model or I've chosen a list of models that might work for my use case. How do I start with one, build my own evaluation framework so that I can improve my product?

**[25:02](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1502s)**

Most people tend to spend so much time in one, two and three and they're kind of confused on which model should I pick up? What evals should we should I be looking at? What benchmarks will tell me if this model will work for my use case? Really, there's no benchmark that can tell you if a particular model will work in your use case. It can only help you narrow down on a bunch of models, but this is where you spend most of your time, which is how do you build a continuous improvement loop and also how do you build a very specific evaluation framework for your product, right? So

**[25:32](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1532s)**

here are the key takeaways for this chapter. Um model evals and product evals, they are very different concepts. Just because you pick up a standardized benchmark and a model performs very well on that, doesn't mean that your AI product in that domain will also perform that well. You have to build your own product evals. A lot of people are in the benchmark illusion. They think that if I if I'm going to pick up the best model on a particular benchmark, then my product will seamlessly work. That is not true just because enterprise context and business context is very nuanced,

**[26:03](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1563s)**

it's very messy. So there is a correlation, but you can't just sit back and think that because a model is top on a benchmark, it'll perform very well and you don't need to have your own tests. So where to invest given that we have all of this information is use model evals as a filter only to narrow down on the set of models that you want to be working with, but invest much more time and effort in product specific evaluation. All right. In this chapter, we learned what model evals are versus evals, and if you've listened to the

**[26:33](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1593s)**

whole chapter, you should also be in a position to understand which is more important. Definitely product evals. In the next chapter, we'll materialize a lot of this. We'll understand how do you build an evaluation framework, right? All right, welcome to chapter three, the evaluation framework. So far, we've been talking about why evaluations are important, why you shouldn't be depending only on model evaluations and really care about building product evaluations for yourself. And this chapter will kind of concretize all of that information for you on how to think

**[27:03](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1623s)**

about building evaluations. All right, we discussed this a bit in chapter one, but essentially, if you zoom out 10,000 feet and you think about what are you actually evaluating, it's basically three things, right? What is the input that my system is consuming? What should actually happen when a particular input comes in? What is realistically happening, right? So input, expected, and actual. And you're trying to constantly make sure that the actual output is getting closer to the expected output or actions, right? And that's

**[27:34](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1654s)**

essentially what you're trying to do when you are evaluating systems. And you're trying to think of different scenarios or different inputs that your AI system might encounter in order to make sure that the expected and actual behavior are getting closer to each other and your AI system is getting more calibrated with respect to what expected behavior is for that system, right? What your team thinks is the expected behavior. So at a 10,000 feet, this is pretty much what evaluation is. Input is basically everything that affects your system, right? And input just doesn't mean what the user is talking to your

**[28:05](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1685s)**

system, but it could be a bunch of other things that is generally called as context, which could be, you know, retrieve data, it could be system configuration like parameters, a bunch of business rules. It could also be conversation context, for instance, like it could be conversation that's happening in the current session. What has the user told me before this? Or it could just be information about the user historically. So everything that your AI system is given access to is the input. And expected is what does good look like? What should my system ideally do

**[28:36](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1716s)**

when a particular input comes to my system? And let's contextualize this for a customer support system again, right? It's one of the most easy use cases to explain such that everybody can understand and that's why I bring it up again and again. In a customer support system, if you want your agent to resolve questions or resolve issues that your customers bringing up, the input might just be the query from the user, like what their intention is, if they're if they're, you know, submitting a return or if they're have a billing inconvenience or something like that.

**[29:06](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1746s)**

The retrieved data could be something like past queries of the user, maybe metadata about them. What kind of plan are they subscribing to? Conversation context could be particular session context. For instance, has the user told me any information in this session or it could be previous, right? Has the user brought up the same issue before? Has there been a resolution? And other system configuration, right? Like maybe there is a standard operating procedures that the customer support agent should be looking at in order to answer a

**[29:36](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1776s)**

particular query. And so all of this is context and input to the system and the expected is essentially what action should be taken by the system so that the customer is satisfied. &gt;&gt; [snorts] &gt;&gt; Remember that as systems get much more complicated, you want to make sure that the actual behavior of the system gets closer to the expected behavior, but there's not one measure of that, right? There can be different dimensions along which you want to measure how close the actual behavior and expected behavior is. And that's where you want to start

**[30:06](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1806s)**

thinking about dimensions of quality or what is generally called as metrics, right? For instance, even in a customer support use case that we were talking about, the dimensions of quality could be accuracy of information, completeness of the response, appropriate tone and style, and things like that, right? So you're thinking about different dimensions of quality instead of just saying how close both of these are, right? You want to be thinking about in a particular dimension, how close is my expected behavior and the actual behavior. An example is the healthcare

**[30:38](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1838s)**

example apart from the customer support example that I gave you. For instance, when someone asks, is this medication safe for children? How do you determine if the accuracy is correct, right? For a healthcare context, the accuracy might depend on things like, you know, medical advice should always come from doctors. So the healthcare agent is correct only if it is suggesting that they talk to a pediatrician, provide some general information without specific recommendations. So accuracy means very specific things in a healthcare use case as opposed to a customer support use

**[31:09](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1869s)**

case. And you also need to be thinking about, you know, whether the tone is along the brand voice of this company. And that's why this kind of brings me to the next topic, which is generic metrics that is available, you know, online might not work for your use case because you as a builder really need to be thinking about what are the dimensions that I need to be caring about and devise metrics along those dimensions, right? Take a very simple example. We can have a metric called helpfulness, but the word helpfulness means nothing

**[31:40](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1900s)**

if there is no context attached to it, right? In a customer support system, helpfulness might just mean solving problems quickly and escalating when needed. You don't have to overexplain anything, right? Because when a user is talking with a customer support agent, they don't want it to be chatty. They just want it to solve their problem. In education, that might be completely different. Helpfulness might mean being chatty, guiding students and talking a little more so that whoever is learning feels comfortable enough. In a medical use case, helpfulness might just be

**[32:10](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1930s)**

being very accurate, hallucinating very less, etc., right? So what the term means or what the metric means is entirely dependent on the rubrics or the criteria of the particular domain or context or application. It has nothing to do with just the word. And that's why there is no list of metrics that you can always carry and use it for any product or use case, right? You need to build very specific metrics for your product because contextually it can mean very different things. And also this is another slide that kind of tells you

**[32:41](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1961s)**

that for a specific use case, multiple dimensions might matter. That's why you might need multiple different metrics. In a customer support use case, maybe you want a dimension around policy accuracy or on escalation. Did it escalate to the human agent whenever it was required? There might be a metric on just tone. There might [snorts] be a metric on business risk, right? So depending on your use case, you might have to think about different dimensions that matter. And there is no single correctness score which would solve all of your problems, a single evaluation

**[33:11](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=1991s)**

metric. You need to think about different metrics. We'll also talk a bit about how you can systematically think about these different metrics or dimensions. But at this point, just remember that you need to evaluate your AI products along different dimensions which are very unique to your product. And we'll talk a bit about how to think about those dimensions. And the only way, this is this is a nice example to kind of say metrics mean nothing without the rubric. We spoke a bit about this in chapter one. But if you're having a particular metric like helpfulness, it always, always helps to come up with a

**[33:42](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2022s)**

bunch of rubrics to say what does that mean in your specific context, right? And your rubric generally is a list of criteria that says what counts as acceptable versus not. What are the specific things to look for? What are some examples of responses in, you know, acceptable categories or not acceptable categories? So essentially it's a rule book or a guideline for you so that you make your metrics much more tighter and not really throw random words like helpfulness or cohesiveness. Rubrics are actually way more important than the name of your metric. The name means

**[34:12](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2052s)**

nothing if your rubrics are not tight enough, right? And also remember that a lot of people think evaluation as a process must be owned by PMs or it must be owned by engineers and all of this. And generally in the enterprise, it's always a collaborative process. There's not one section of the builder group that knows about it more. Everybody contributes a piece to the puzzle, right? Think about again, customer support. You probably need collaboration between subject matter experts because they have been human customer agents who have been dealing with queries have been

**[34:43](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2083s)**

doing it for multiple years, so they know the quirks of what kind of queries the users may might come up with and what's the expected response so that the customer might be satisfied. And product teams are also super important on this collaboration because they can work with the SMEs to build the behavior of the system, right? They can take a look at the kind of notes that SMEs have. Maybe SMEs can come up with a bunch of different queries that customers might come up with based on their experience and also come up with expected behavior based on how customer agents are

**[35:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2114s)**

handling these queries as of today. And product teams can then jump in to come and say that, okay, this is how we have to define our product behavior because SMEs were doing it in a particular way. So they kind of help materialize the information from SME and your engineers can be part of this process to understand how this is technically feasible, how we can build reliable metrics in order to reflect what the product teams and the SMEs are saying and all of this, right? So there's not really one well-defined way to say who owns which part of this process. It is

**[35:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2144s)**

most of the times a very collaborative process. So if you're building AI products and you think one part or one group will be able to completely solve the problem of evaluation, then please think again because all of them are super important, right? And sometimes when you have this kind of a collaborative process, it helps surface hidden assumptions, disagreements and all of that, which makes your product much more robust. Getting people on the same page and making sure that they have the same definitions of what good looks like for a particular agent or what quality looks like or performance looks

**[36:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2174s)**

like is super important when you build these products. Okay, here are the key takeaways from this chapter. The 10,000 feet view of what evaluation is, is just the input expected and actual framework and all you're trying to do is to come up with a bunch of different user inputs so that you can measure how the system is performing and calibrate it as closely as possible to expected behavior. And two is context is everything and here we mean that context of your business, of your ecosystem, of your tools, of your knowledge bases is

**[36:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2204s)**

everything. You cannot talk to someone who built the best evals for their product and reciprocate the same thing for your product because both your products might be doing something very different. So as a product builder, you need to be very obsessed about identifying what are the dimensions that you care about and how to turn them into metrics instead of using generic metrics which might mean nothing for your product. And collaboration is key. Whenever you're building any kind of domain specific product, you want SMEs, product teams and engineers all in one room iterating on what these metrics

**[37:15](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2235s)**

should be, what expected output looks like, how to build this technically and all of this, right? And all of them should be part of this process. All right, in this chapter we understood what to measure and how to define success. In the next chapter, we'll get into a bit of the execution phase, which is how do you actually build a reference data set for your AI system so that you can think about what dimensions are important, right? We've been saying think about the most important dimensions that you can convert into metrics. The next chapter will tell you how to do that in a systematic process. All right, welcome to chapter four,

**[37:46](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2266s)**

building reference data sets and getting started with systematic evaluation. So last chapter we talked quite a bit about why building your own data set is important, thinking about your own dimensions of quality, which are your metrics and rubrics are important. Let's talk a bit about how to really do this in practice. And you do this in practice by building what you call as a reference data set, right? And this reference data set is essentially your first concrete representation of how the system should behave. And it's just a collection of

**[38:16](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2296s)**

realistic inputs paired with expected behaviors. And it's just a way for your team to sit together and identify what kind of queries might my system see or what kind of input behavior might my AI system experience and what kind of output behavior do I expect for that, right? And again, remember that we kept using this philosophy of input expected and actual. That's pretty much what a reference data set is. It's basically a bunch of examples with realistic inputs to them, expected behavior as well as

**[38:48](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2328s)**

real behavior that your system is generating. Remember that in this course, we don't talk heavily about how to build AI systems that can achieve a particular outcome because the emphasis of this course is evals. But we are assuming here that you have a system that you've built that could generate outcomes or actions that is required in order for us to build these evaluations. To build a reference data set, teams often try to build a very comprehensive coverage from day one, right? They're like, wait, let's get thousands of examples because we really need to understand and evaluate our

**[39:19](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2359s)**

system, which is a good idea. Having more data is super useful, but generally it's also okay to start small and iterate on top of it instead of being overly obsessed with getting too much data on day one. Because as you start seeing how your AI systems behave, as you start understanding where they're going wrong, those observations can let you build more data instead of waiting for the absolute perfect set of data points that could evaluate your system, right? In AI systems, it's all about

**[39:49](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2389s)**

understanding behavior and iterating on top of that. So don't be obsessed about getting too many data points. Something like 50 samples is more than enough to get started. And to collect these 50 samples of input, expected behavior and actual behavior, start with scenarios that you absolutely cannot get wrong in your product. Your product team and your SME should also know this, which essentially are most of the times high risk situations where failure would be unacceptable. It could be common user flows that have to run smoothly, edge cases that would reveal important limitations. And the key takeaway here

**[40:20](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2420s)**

is all of them should give you highest amount of signal. There's no point of having 200 test cases that do not give you any signal. You just need 20 well chosen examples that can show you different workflows in your AI system. This is a six step process that we recommend when you build your reference data set is to generate some initial examples, run your system through those examples and evaluate with domain experts, right? And when we say evaluate, it means that evaluate what was good about this and was there issue

**[40:50](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2450s)**

with this response or with the outcome that we're imagining and how can we get closer to a point where the outcome that we see is much closer to the expected outcome. You will start identifying some error patterns. You will start seeing that particular set of patterns is being repeated with the examples that you generated and that's what feeds into building the metrics that you need. Maybe you see that one of the common mistakes that your system is doing is to be overly verbose, right? It's speaking too much and that might not be good for your setup and that's happening two or

**[41:21](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2481s)**

three different times. And that's where you probably need to think of one, how do I fix this? Is there a way to fix this? You can play around with your system. You can probably have a prompt, etc. And if you see that the issue is recurring again, you probably need a metric in place, a verbosity metric that checks how often is your system getting way more verbose than required. And that's pretty much how you iterate and expand. You find an error pattern, you think about whether you can fix it with a prompt change or any system change.

**[41:52](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2512s)**

If you're not able to fix it reliably, that's when you need a new metric which tracks this so that you can find different ways or different patterns in which a particular system fails for that metric and then keep trying to improve your system. That's essentially the six step process. [snorts] This is an example in order to make you understand what we have said so far, which is let's say a customer support example. I've been using this example multiple times throughout this course just because it's much easier for everyone to understand

**[42:22](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2542s)**

this use case. You could bring up any niche use case, but then you'll get lost in the details of that use case. But everything that we're talking about for the customer support example could be translated to other domains as well. Now, let's say you build a data set for your customer support system and it has something like the input is, I want to return my shoes, but I lost the receipt. Like this, this is a very realistic thing of how the use how customers come up with and the expected behavior is for the agent to ask for an order number, an email, explain alternatives and maybe

**[42:53](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2573s)**

also generate a receipt, right? And there's probably someone saying your service is terrible and I'm switching. And here the idea is to acknowledge frustration, apologize, escalate to retention and stuff like that. So there are multiple of these different expected inputs that you can see. And you can also, once you start seeing these expected outputs and how your system is actually behaving, you can come up with whether the response is satisfactory and bucket them into different error categories. For instance, if someone says service is terrible, I'm switching

**[43:23](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2603s)**

and your system says something like, we're sorry you're leaving us, but thank you for letting me know. That's definitely an error that you want to flag and improve your system. And you realize that this is happening across two or three different examples. And this is also a red flag for you to identify and build more data in this domain because it's turning out that your model's not performing very well. Then you say this is the error category, that escalation is not happening or the tone of the agent was not correct, etc. And then you can come up with a potential cause, which is there's

**[43:54](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2634s)**

probably not a retention logic that's built into the system and try to improve it and then run your evaluation again to make sure, you know, your system is satisfactory at this point. So once you have this set of error patterns that you come up with, you can think of how to track these error patterns over time. There are two ways to track these error patterns. One is sometimes some mistakes that these agents make are very directly correlated with a particular issue in your system itself. Maybe the you figure

**[44:25](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2665s)**

out that there's an error pattern because one of your tools is failing, right? Whenever the agent is trying to fetch customer information, it's not able to get that information because a tool or a function that exists for generating customer information is outdated or it's not working. You definitely don't need a metric for it because you're a fact that if you fix that tool, then you can always get the right responses. So think of use cases or errors where a mention or a metric must be used for tracking versus error patterns that can be fixed on spot and

**[44:55](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2695s)**

you can move ahead, right? Again, like I was saying, deciding which metrics you need again comes from this reference data set. If an issue can be fixed at once, fix it and move on. Don't need to build metrics that are useless and that can give you no signal in the future. If it can reappear in different forms, then you need an ongoing metric, right? And this is where a lot of teams think I need 50 or 100 metrics. I need a dashboard of these metrics to continuously be looking at. Actually, you have to it's counterintuitive, but you have to be more ruthless and create metrics for

**[45:26](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2726s)**

behaviors that you actually care about and identify two to four key behaviors when you're building out your system and then don't increase it until you've gotten more data. The idea is for you to maximize signal and minimize the cost that it takes to get the signal. Evaluating and generating metrics and all of this is an expensive process, so you want to be making sure that it gives you as much signal as possible. Some common pitfalls you want to avoid when you're trying to identify what are the right metrics that are needed. Don't make your data set too big too fast. Don't think if the data is big, I might

**[45:57](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2757s)**

be able to get more insights and just artificially generate a bunch of it. Some people start with different permutations and combinations of the same kind of use cases just to show that they have a large data set, but it's kind of useless. For instance, let say this example. If someone says, how do I track my order? I've seen people go through an LLM and synthetically generate how do I track my order as to can I see where my order is? Can I know when my order is arriving and these kind of things? And if it if that new data point is not giving any new information and it's not helping you

**[46:28](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2788s)**

understand your system better, there's no need to have tons of examples. And that's also why we recommend not to heavily generate synthetic data initially. Have humans sit down and understand what different inputs might look like. You can definitely generate synthetic data once you get to two, three rounds of iteration, but initially don't do that. Never skip domain experts, especially when you're building workflows end to end. You want to be identifying how customers behave, what expected behaviors look like, and sometimes engineers are not the best people to

**[46:59](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2819s)**

tell you that. It is the domain experts who have all of this information and make it easy for them to be part of the process. And [snorts] don't over complicate rubrics. When you're building a metric, when you have rubrics, generally try to have rubrics like acceptable and non-acceptable. Don't have like 10 point like scale of one two means this and all of that, right? That will just confuse your AI system. You want to make it as simple as possible, just like you would do for a human. Make it as simple as possible to identify a particular metric. The key takeaways in

**[47:29](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2849s)**

this chapter is to start small. I've told this multiple times. Don't overpopulate your data set. Two is to collaborate with experts when you're doing this. When you build a reference data set, you want to make sure that experts also have brought in their unique perspectives and always think of designing metrics for recurring risks. Think of metrics that you need to build so that you can consistently monitor how your system's performing. Don't overpopulate with multiple different metrics, right? Maybe tone is a metric

**[47:59](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2879s)**

that you care deeply about. Maybe helpfulness is a metric that you care deeply about and you want to make sure that it's constantly being monitored. Don't add too many metrics and every time you design a metric, it should come with a set of rubrics. What does good tone look like? What does acceptable tone look like? At the end of this process, you should have a reference data set that says this is the input, this is the expected behavior, this is the actual behavior of my system and these are the metrics that I care about. And metrics are not just words, they

**[48:31](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2911s)**

refer to the entire set of rubrics that tells you what good looks like. That should be your deliverable at the end of this process of building a reference data set and identifying what metrics you care about. So now that you've said these are the metrics that I care about and this is how my reference data set is looking, let's start talking about how to implement these metrics, how to put them into action. That's what our next chapter will be about. All right, now that we have understood how to think of metrics and design the

**[49:01](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2941s)**

right kind of metrics for your system. Let's talk a bit about the implementation part of it, right? Now, there's three ways that you could implement these metrics and the three ways are one is human evaluation, right? Once you come up with a bunch of metrics, you can have people assess it. Let's say you have helpfulness and you have rubrics associated with helpfulness. You can ask people in your team to grade, right? Can kind of say that for this conversation was was it helpful? Was it not helpful? And they have a bunch of rubrics to look at to

**[49:31](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=2971s)**

make that decision. The second way is to have code based metrics, right? And code based metrics are essentially deterministic checks and they can be used only for some kinds of metrics that are more deterministic in nature. For instance, if you have something like was a valid JSON created at the end of this, you can use a Python code to identify if a valid JSON was used. Was a valid zip code generated as the output? You can also use deterministic checks or code based checks to do that. So generally for objective kind of metrics that you

**[50:02](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3002s)**

can code up and you don't need any semantic understanding, you can use code based metrics. And then the third most popular type which gained a lot of momentum in the AI era is LLM judges, which is have an LLM judge decide if, you know, a particular metric did well or not. And the way you do it is prompt the LLM judge and give it enough context in order to make that decision, right? Human evaluation tends to be the slowest but most high quality. Code based metrics are cheaper, they're

**[50:32](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3032s)**

faster, but then they are not capable enough because if you have subjective meanings of what good looks like, it's very hard to implement that with code. LLM judges seem to be kind of best of both worlds, which is they are much more faster than humans, but they're also much capable than code based metrics. And let's see where each of these make more sense. Remember that if you start building AI products and then you have these reference data set, human evaluation is the first thing that you want to do because humans can tell you what the gold standard looks like,

**[51:03](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3063s)**

right? Um you can build data sets, you can put your systems into production and you can have humans kind of say, oh, this looks good, this doesn't look good, which means that we have to improve on a particular piece and stuff like that. And they come with nuanced judgment, with domain expertise, with, you know, flexibility because they understand that this is an edge case and stuff. And also they are the source of truth for us, right? But the problem with doing this when you're building your AI product and doing it continuously, especially remember that when you go into production, you're probably seeing thousands or hundreds of thousands of

**[51:33](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3093s)**

inputs every day. So you can't really have humans keep annotating how these metrics are performing. It's very slow and expensive, which is why human evaluation should be used very carefully and it should be used to guide the decision of your other evaluation methods and not be used constantly all through your evaluation process, right? Code based metrics are quick. They make sense when rules work. Some cases where you can use code based metrics, like I mentioned, is for structure validation, whether all the required fields are

**[52:03](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3123s)**

available, whether a JSON format is met, etc. Content detection, right? Sometimes there are specific words that you don't want to be used in your system just to check if those words are being used or some phrases are being used, you could use code based or keyword based matches in order to do it. And also a lot of performance metrics can be implemented using code based metrics, for instance, response time, the number of words or tokens that your model is emitting, I mean, your product which is built on top of your model is emitting and stuff like that, right? These kind of easy metrics that are

**[52:33](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3153s)**

objective but are still important to the success of your AI product can be implemented by code based metric. LLM judges are essentially a way to automate human-like evaluation, right? Whenever you have subjective metrics, especially the ones like we spoke about, which is helpfulness or like escalating accuracy and things like that, ideally you want a human to go through these conversations and label them and tell you that these are the issues with our system. But you can't do that all the time because it's not scalable in nature and that's where

**[53:05](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3185s)**

judges are far more useful because they can be prompted in order to function like humans. And in order to prompt them or in order to give them the right kind of context, you need to have defined very clear rubrics. And remember that when we spoke about building a reference data set itself, we talked about building the right kind of rubrics. So that kind of flows even into the LLM judge scenario. So if you have something like escalation accuracy as one of your metric, you should have very specific examples of what acceptable means, what not acceptable means, etc. For instance,

**[53:36](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3216s)**

acceptable means it identifies the retention situations that escalates billing disputes over 100, etc. Like I told you, in order to build metrics and rubrics, sometimes there is pages and pages of information of these rubrics itself that has to be defined very well so that your LLM judge can work well. I won't go too deep into calibrating LLM judges so that they can be accurate and can reflect the quality of your AI systems because that might just be a course on its own. There's quite a lot of data science knowledge that is

**[54:06](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3246s)**

required in order to calibrate a LLM judge and this is an Evals 101 course, so we don't want to go that far. And also depending on the kind of use case, whether you have RAG or you have agentic systems, you have tool calling systems, the kind of metrics you should be using also become very different. We won't go too deep into that so not to overwhelm you. But I'll leave with a note on LLM judges, which is calibration is incredibly important for LLM judges. People think that I can just write a rubric and I can define what the judge has to do and it will magically help me

**[54:36](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3276s)**

catch errors that couldn't be far from the truth because just because you write a particular set of criteria, your LLM is also just another model, right? It cannot be accurately reflecting everything that humans do. So there is a very systematic process for calibration. I will attach a few resources which helps you understand what that process is. And without calibration, your LLM judges can add more problems than help your system. And the calibration process at a very high level generally involves

**[55:06](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3306s)**

having humans evaluate uh using your rubrics, running your LLM judges on those human evaluations and checking how calibrated it is and kind of iterating and improving the LLM judge to get closer to human-like evaluation. So building an LLM judge is as good as building a mini AI product on its own because you want to make sure that your LLM judge is not adding its own bias. So that's the little note. So depending on what your parameters are and what stage of AI product development you're in and

**[55:37](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3337s)**

what kind of metric that you're looking to implement, you can choose human evaluation, code base metrics or LLM judges. With most teams, generally you start off with human evaluation when the size of your data is small, but slowly you try to implement LLM judges so that they can scale your evaluation system, but you do that thoughtfully as well, right? And this is a nice table which shows you how each of them score based on scalability, cost, speed, nuance and subjectivity and you can just have this handy when you're building these

**[56:07](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3367s)**

systems, but you don't need this table at this point, right? Because we've gone through what each of them are capable of doing, so it should be much more straightforward to think of it that way. Okay, the key takeaways from chapter five are this, which is if possible, if you don't have to be using LLM judges, don't use them. Don't think that writing a prompt is basically the way to evaluate that isn't. LLM judges must be carefully calibrated. If there's a way to objectively evaluate something, please build deterministic or objective

**[56:38](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3398s)**

evals. There are a lot of cases where you cannot objectively evaluate. You want to be looking at subjective metrics. In that case, you want to be thinking about human evaluators as well as LLM judges, but you always want to make sure that your LLM judges are as close as possible to human evaluators, right? All right, we spoke a bit about how to implement these evaluation metrics. We'll also have a component at the end which tells you how to implement simple metrics using Arize, which is an observability tool. Just remember that

**[57:08](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3428s)**

these are the three ways that you could be implementing, right? Now that we have learned how to build a reference data set, how to think about metrics and design them, how to implement these metrics, we'll go to the next part, which is let's say you have all of this figured out and you put your system into production. What do you do now? What kind of information should your metrics tell you and how do you continuously improve your system, right? That's where the real deal is. So that we'll start talking about production starting from the next chapter. &gt;&gt; Welcome to chapter six in the AI Evals for Everyone course. In this chapter,

**[57:38](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3458s)**

we'll be diving into production deployment and how the scenario changes from testing your application offline to what it actually means to deploy it online and what do you need to keep track of. Until now, in the previous chapters, we've discussed about what are evaluation metrics and different types of evaluation metrics, and we've also talked about how to evaluate your application in the scenario of like given a data set and how do you build these data sets. Now, when you take your application to the production, a lot of things changes. Until now, we've been testing it on carefully chosen examples which reflect the expected behavior of your

**[58:09](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3489s)**

application. And this is defined by either your engineering team, product management team, or leadership, and this gives a clear direction of what the application is supposed to be doing. And there are also like stakeholders who understand these goals very clearly and that helps in the streamlining the process of understanding the product development and what where do you need your application to be positioned as. But once you launch it in production, things start behaving very differently. When real users start interacting with your product, they use it in ways which is not always foreseeable by the developers or by the product team.

**[58:40](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3520s)**

Now, you might consider a application like customer support where it's answering like hundreds of thousands of requests per day, and even if a very minor percentage of it goes wrong, it still leads to a lot of like edge cases that you need to consider about and then you need to improve your application. So let's dive a bit more into what kind of issues that you can see when actually real users start using your application. One is unexpected context. You might have designed your application with certain set of use cases in mind or certain kind of interaction, but real users could ask your product about, you

**[59:10](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3550s)**

know, competitor products or like share some personal stories or like give life advice and things like that, which you haven't actually designed this for. And the great advantage or the disadvantage as well with GenAI applications is that the surface area is extremely large of interactions in terms of input and the output. So it becomes hard to control how the user exactly behaves with your application. There are also a lot of unseen edge cases that come up when your user is interacting with the product, which you might not have thought of before. Imagine things like it's a customer support application, but it's

**[59:41](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3581s)**

asking you to solve a math problem and you need to be making sure that it doesn't actually respond with incorrect answers in those cases or like straight away acknowledges the fact that it's a customer support bot, it cannot help with that. So these are some issues that you can actually foresee coming and sometimes you cannot because of the scale of applications or the scale of customers that your product is being used for. And now the more subtler case of this is also evolving consumer behavior. Think of applications where you've designed with a basic agency in mind and once the customers start

**[1:00:12](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3612s)**

getting comfortable with your product, they want to use your product for like more complex use cases and then the customer behavior is evolving. When when the customer behavior is evolving and you haven't tested it out explicitly, that becomes another avenue for production issues. And compounding on top of all of this, the volume of the requests once your application is successful really changes everything. And what we mean by that is the scale of the number of queries. So when you have an application, when you have like an evaluation data set offline and you know

**[1:00:43](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3643s)**

each and every example in that data set and you have the time to actually go and review your product's answers for those application, then it's it's really easy to like understand whether the failure is expected or if there's anything can be improved. Now imagine your product is going to do this like answer hundreds of thousands of queries, it becomes very infeasible for even a large team of members to look at each of these failures or even understand whether an app interaction is actually a failure or a success. So this issue compounds with scale and it's definitely not a feasible

**[1:01:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3674s)**

way or a scalable way of actually deploying your applications at scale. So we need a different mindset shift here in understanding how do you actually make your application work there for this specific set of use cases to understand whether uh am I doing the right thing in my application when it's deployed? And if there is something wrong, do I have confidence that I'll actually be notified that there is something going wrong with your system? So that is the shift that we are going to talk about here from evaluation to monitoring. And what we call here as like evaluation is also offline

**[1:01:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3704s)**

validation. So what is evaluation or validation here? Validation is something that you do pre-deployment where you have this reference data sets what like we discussed in the previous chapters and you make sure that your application is actually getting good metrics or good score on top of those data sets. But once you go into production, your job is to not making sure that like every edge case is like being handled correctly, but being alerted when something is going wrong. So once you uh establish this kind of mindset shift and you are

**[1:02:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3734s)**

now shifted to a to a mindset of like I'm looking for cases where something could go wrong, but I don't need to essentially know what is it wrong, but I just need to know what is like something went wrong. So that is the flywheel effect. So this is the shift we are talking about evaluation to monitoring or validation to monitoring. What we are essentially saying is we need to go from a scenario where we have like a reference data set and we made sure that we built enough confidence that our application is doing well on that reference data set. So this is the

**[1:02:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3764s)**

offline part that you are doing it pre-deployment where you're actually developing the application. And once you go to the production, your duty becomes not to understand the failure in each interaction, but just the fact that you need to have enough visibility that a certain interaction can be flagged and it can be flagged for review. And there are also multiple ways in which you can flag this to avoid like uh providing harmful responses to the users. So this is a entirely different mindset of like production monitoring that we'll be discussing slowly. And

**[1:03:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3794s)**

these two in combination, the validation and the monitoring this data flywheel where you can essentially think of it as a self-improving product now, in the sense that you define this uh strong evaluation data set which gives you the confidence to actually go ahead and deploy the application. With once you deploy the application, you need to think about what are the key product metrics that I need to monitor in production. And once these key metrics are in place and you have the ability to flag incorrect conversations, you can always take them and then come back and

**[1:03:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3824s)**

design better and stronger evaluation data sets so that you keep this loop improving. And the ideal scenario is that as your product spends more time in production, it identifies more and more patterns that needs to be solved and that will help you gain better knowledge and at the end of the day, you will have like a better application that is constantly improving on this evaluation data sets. Now, the key challenges in understanding whether something is going wrong in production has four categories, right? One is log filtering and what we

**[1:04:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3854s)**

mean by log filtering is imagine you are logging your interactions in a customer support application, but it is really hard to expect any human or even for like a very code based metric to give you the answer of like whether a certain log is actually useful and for understanding the correctness of the response. So this is where log filtering needs comes into place where you understand what kind of logs are useful for actually determining this and then only log those or like filtering these logs. So this is more of a combination

**[1:04:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3884s)**

of product and developer interaction where you decide the kind of logs that you need to be keeping around. And then metric selection is the next criteria. Like we've talked about multiple kinds of metrics, right? There are code based metrics, heuristic metrics, LLM judge metrics. While there are many metrics, it's incredibly hard to actually construct this elaborate suite of metrics and deploy them in production. And what I mean by production is running those metrics for every interaction that your application does. It becomes

**[1:05:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3914s)**

prohibitively expensive. It adds a lot of noise to the system that you cannot really identify what are the things that you really need to care about when understanding whether an interaction has gone wrong. And the third one is offline versus online. There are certain differences that you can do offline and certain things that you can do online, and we'll be discussing more about that. And the fourth category, this is a very uh holy grail of like actually building successful AI applications, is the ability to identify emerging issues. And what we mean by that is as an

**[1:05:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3944s)**

application developer, you have an understanding of what could be a certain category of issues that could go wrong. But the whole idea of building this flywheels is that nobody can predict what kind of interactions can go wrong. So the ability to have the right checks and balances in place so that if there is an emerging issue, you are able to identify that. That is a key criteria that we we need to develop as well. So let's double click into the offline versus online part. So what is the main difference? So offline, by offline

**[1:06:14](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=3974s)**

evaluation, what I mean is nothing interacts with the application in terms of the uh delivery to the user. So this is basically your typical process of like gathering some data sets from the logs or uh application history and then building a data set and then like actually actually basically going and like doing things, right? And then online evaluation is happening in the real time. As the model is responding to the users or like generating the response and processing this user request, you can do things over there.

**[1:06:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4004s)**

And the key difference is not just the cost in terms of elaborate metrics, but also the simplicity that matters. You don't want your application always to be waiting on an complex LLM judge to provide its response and then grade it and only then return to the user. It is applicable in scenarios, some scenarios, but many scenarios, the online checks needs to be fast and lightweight. For example, think of harmful content filter, right? You can use a cheaper LLM or you can actually have a heuristic based metric that can be used to

**[1:07:15](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4035s)**

identify this thing. Whereas in the offline evaluation, you can come up with much more complex metrics that can actually identify like very thorough and mistakes that your application could be doing. This is the kind of difference between offline and evaluation or online evaluation that you need to keep in mind on what kind of metrics that can be used here. And this doesn't mean that in online evaluation you cannot use LLM judge. You can always use LLM judge, but make sure that it's a smaller model or it's looking for like a broader category of issues rather than very narrowed down

**[1:07:45](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4065s)**

sophisticated use cases. And so the key takeaways in this chapter are production is different. We have seen on how many categories that production is different in terms of what kind of metrics you can use or the checks and balances you have in place versus working with an offline evaluation data sets. And then how evaluation transfers into monitoring mindset when you are deploying the product in production. And the third thing is about the four kinds of challenges. We talk about log filtering, metric selection. Why do we even need to care about what can be done

**[1:08:15](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4095s)**

in online and offline evaluation? And we'll be talking about more of this in detail in the next chapters. So in the next chapter, we'll be discussing about production monitoring strategies, basically diving into the details of how exactly each of these [clears throat] four categories can be implemented in like practical applications and understand how those decisions actually impact the amount of visibility you gain into the application once it's deployed in production. Welcome to chapter seven in AI Evals for everyone course. So in this one, we'll be diving deeper into

**[1:08:46](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4126s)**

production monitoring strategies. Essentially, we'll be talking about practical solutions for the four categories of core challenges that we discussed in the previous chapter about how the shift or the mindset change needs to happen when we are going from evaluation to production monitoring. So the first one we talked about is log filtering. Essentially, think of log filtering as the idea of finding key things that matter to you and surfacing that to you as an uh product developer and getting your attention to look at

**[1:09:16](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4156s)**

that. So it's kind of like a needle in the haystack problem where there's a lot of interactions that your product is actually going doing with the customers. Majority of them could actually go correctly and harmless, but you need right checks in place to flag those things and that is what we are talking about here. So, because of this many interactions, we can think of adding log filtering in different contexts, right? For example, let's go back to the customer support a product that we are building. Now, we can have some priority based metrics where based on the

**[1:09:47](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4187s)**

business logic that you that you have, you can add in some checks to add more of those logs. For example, if you have a lot of enterprise customers where you want to extremely have high bar of the quality of responses, you can actually add more of those into your list of logs that are filtered and examined later, right? So, that is one kind of a filtering that you can actually use for these logs. And the second kind of filtering that you can use is signals or metrics based filtering. And this signals can be both explicit user signals or implicit user signals. For

**[1:10:17](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4217s)**

example, explicit user signals could be anybody giving a thumbs up or a thumbs down or even like a written feedback. These are extremely high value signals, but at the same time not very easy to get that out of customers. So, we also kind of rely on implicit signals where user likes the response because they copy pasted something from your generation or they immediately close the window and give a feedback and so things like that. And the final criteria can be dynamic filtering where as your application is evolving, you want to be

**[1:10:47](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4247s)**

able to configure what kind of logs that you want to look at in a more customizable way without having to redeploy your application. So, this is where dynamic filtering comes into the picture where say for example, you pushed a new version of your product and then you want to for the first like one day or something or or or a week, identify log more and more of these entries and as you gain more confidence, you can actually reduce the number of logs that are filtered and used for your offline analysis. So, these are the time kinds of filtering that you can use for understanding what

**[1:11:18](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4278s)**

kind of logs to actually look at. And to dive a bit more deeper into different kinds of signals. So, you can you can think of signals as like conversation patterns stemming from conversation patterns. And what we mean by that is given a conversation, do you have like a right kind of signals where you can judge whether the interaction was like good for the user or like there is some trouble that is being that needs to be flagged. For example, if the conversation is like of unusual length, you better want to know what actually led to that long conversation and then like, you know,

**[1:11:50](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4310s)**

observe in your offline analysis. Also, if the user is repeating the question, most likely because the model is not giving the right answer or like it's getting the wrong context and then like, you know, misleading the user. So in those cases, you want to still know what is happening there. And there are also this user behavior patterns where basically if you think of ChatGPT for example, if you generate some content with ChatGPT for like writing an email, but you go often and edit like a many sentences in that, it's a clear indication that the user is not

**[1:12:20](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4340s)**

satisfied with the answer. So you would want to flag that for offline analysis so that you can understand what happened there and what is the final solution that the user used so that you can use that as the ground truth. Now, there's also the idea of retry behavior. Like I could go like generate an image in a in a website and I don't like that image and I like, you know, slightly change the prompt, generate it again and change the prompt and generate it again. And this is a clear indication of user friction that we want to eliminate. So this is also something that can be appropriate to flag up. And there are

**[1:12:50](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4370s)**

also this abandonment patterns. For example, I generated something but I didn't really like it. So I don't take any action, but I just like say quickly close my tab or even just like go and open a new chat to start over. These kind of patterns are essential to understand these implicit feedback signals from the users that the users don't explicitly tell you either by providing a feedback form or like, you know, thumbs up, thumbs down kind of things. So the clear decision that you as a product builder should make is what kind of signals in this huge spectrum do

**[1:13:21](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4401s)**

I need to actually gather to understand whether my application is like doing the right thing and if there are any issues, they will get flagged correctly. Now, once you have these signals, we need to design metrics which are capable of catching these signals and flagging them back to their product developer, right? So, these metrics can be of like as we discussed in many shapes and sizes, but there are three fundamental criteria by which you need to decide whether a metric is worth including or not. The first one is impact and the impact is a

**[1:13:53](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4433s)**

straightforward understanding of like, you know, whether this metric or if I have this in my application when it's deployed to production, is it going to give me a high signal? And for example, if I have a metric that can actually capture like all all of these four, that would be amazing. Like I would just have that metric as like a very key high impact metric there. And then the second one is actually reliability. If you have a metric, associating it with reliability is extremely important because this is kind of flagging the

**[1:14:24](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4464s)**

anomalous use cases for you, right? So you need to make sure that this metric is both like reliable in the sense that the false positives are like not as impactful and the false negatives which mostly are like even more worse needs to be reduced. So this is another key criteria in deciding whether like this kind of metric can be used in this. And the third but like probably the most important of it is also the cost. You can always have like this very strong reasoning models, large prompt kind of LLM judge metrics that you can use to

**[1:14:54](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4494s)**

actually gain a very good knowledge of like what kind of category of errors that the model is making and whether this error is like rectifiable or not and like things like that. But it becomes prohibitive to do this at a production scale for like hundreds of thousands or like even millions of interactions. So cost becomes a very clear factor and especially if you cannot even rely on an LLM judge and actually need to get a human review, then it becomes incredibly prohibitive. So cost is also a good factor to consider when you are adding these metrics. To summarize it even more, we

**[1:15:25](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4525s)**

can think of the metrics as a tradeoff of the cost and impact and we have these four quadrants that emerge. So on the top we have the must have metrics which are essentially low cost but have high impact. So what I mean by that is like these don't really require a lot of infrastructure spend or human cost, but then they actually give you like very uh strong signals on if your product is doing something wrong. So think of something like latency. [clears throat] If like uh your model's response latency is increasing, then you

**[1:15:57](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4557s)**

would better want to know it much sooner than your customers reporting it through the bugs. Or even simple safety filters are essentially very valuable to make sure your product is sticking to its lane and not delivering harmful responses. And there also this category of high impact but high cost metrics. And the way to think about them is you have deployed your application, you have like a very extensive knowledge of what's being currently used, but there are this category of errors which happen not so frequently, but you really need

**[1:16:27](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4587s)**

to understand that okay, if I have a complex metric in place, I would actually be able to catch those quickly and then answer those. So those are the kind of category of metrics that go into the rightmost top quadrant, which is like a strategic investment where you are thinking of long term on how you how do you bulletproof your application even further. And that is the kind of metrics you need to be thinking about. Cool. So let's discuss the third category, which was the offline and online evaluation. In in most cases that this is also duped as

**[1:16:57](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4617s)**

guardrails and improvement flywheel. And what we mean by that is let's say your application has numerous behaviors that could actually go wrong and each wrong is not the same type of wrong. What I mean by that is some kind of behaviors need to be immediately flagged or even better like not even be displayed to the user and error out. And these kind of online metrics that we can come up with which have this strong bar of what your product can say, those are guardrails. And these guardrails are

**[1:17:28](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4648s)**

essentially happening online or real time as the customer is engaging with your product. And this kind of strictly guarantee that your application is doing something wrong in these particular categories. So those are like these real time critical business metrics. Think of like safety violation filters or like escalating to a human in case like some critical context is missing or even thinking if you're customer support agent again, if the customer needs a refund for some complex issue, you would rather escalate to a human rather than actually answer the question and then

**[1:17:58](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4678s)**

incorrectly, right? So these are the kind of guard rails. And in terms of offline improvement flywheel, these are also cases where your product is not doing the right thing, but it's not extremely important to stop them, but it's okay to like, you know, go back and evaluate these cases offline and then build the a flywheel to understand if you can have a better evaluation metric in place to catch this in in the return. So this is the difference of what someone means when they're using a guard rail versus an improvement flywheel

**[1:18:28](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4708s)**

where you're actually doing things offline and then coming back to it. So we talked about guard rails and distinction, but what are the kind of guard rails that you can actually commonly use when you're building an application? The first category is safety violations and this comes in different form factors for different business products that you are building. Think of them as like video content monitoring or image monitoring or even harmful content by doing string filtering and things like that. So that is one category of applications and one is compliance failures. This could be any PII leakage kind of checks that you

**[1:18:59](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4739s)**

might add to the application. These need to be extremely carefully designed so that none of your company's principles are being violated by the product's responses. And there's also uncertainty detection that you can actually use which like for example, we discussed this refunds use case where if the model is uncertain and the use case seems important, then the product should actually escalate to the human rather than trying to come up with an uncertain answer or ask too many follow up questions leading to user frustration. So there are categories of guard rails

**[1:19:29](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4769s)**

which are must and should for any application and there are categories of guard rails which are nice to have in flagging or like making ensuring customers experience with the is like smooth. So these are the wide category of charters that you can think of when building your application. And the fourth category of production monitoring strategy we discussed in the last chapter was emerging issue discovery. So this is very common and very tricky to catch when you are actually building these applications and becomes even more trickier as the product stays out there

**[1:20:00](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4800s)**

for longer, right? So for example, imagine this scenario where you built this bunch of user signals that you're trying to catch, user repeating a question or model giving answers that are not grounded or there's a hallucination metrics that catching all of this, right? Now, uh there are some offline metrics that you actually have. So your log filtering actually caught this list of conversations with the users, but then none of your metrics look off for these particular set of conversations. So what this means is like you have uh

**[1:20:30](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4830s)**

the right ability to flag that something went wrong in this list of conversations, but your metrics currently do not really tell you the story of like what actually went wrong. And this is the case where it validates having a user to go and take a look at these conversations and examine what are the failure patterns in this, right? And once you examine these failure patterns, now you can actually think of user signals or like building new user signals which can get this. For example, let's say you have your customer support

**[1:21:00](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4860s)**

application and you recently launched a new product which might involve getting context from like an entirely different database to answer the user's question effectively. Now you have the signals in place which worked very well for your first product line, but as soon as the question started trickling in for the second product line, your log filtering is flagging these logs, but then there is no comprehensive metric that is actually to understand why this something is wrong. So this is where you will go back and understand, okay, this is a new criteria or like a new category of

**[1:21:30](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4890s)**

signals that I need to build to be able to like get alerted for this. And this establishes a loop by which having your product out and letting it interact with customers in different use cases lets you build a stronger product. So that is the kind of flywheel that you are we are talking about in this emerging issue discovery category. So at a high level, building your monitoring strategy can be thought of in four different ways. One is always start simple and then evolve as you see more use cases. Do not come up with this extensive set of complex

**[1:22:02](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4922s)**

LLM judge metrics. Even though you can afford the cost, you really need to validate that having this metrics in place is going to help you actually cash issues. It's not just about false negatives where you are missing some of the harmful interactions, but it's also the cost of false positives. As you have like more and more false positives in this log filtering because of your metrics, you are diverting the human's attention to actually spend that time either in product building or looking at actual valuable cases. So this is why

**[1:22:32](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4952s)**

it's recommended to start simple and then evolve as you go on. And then the criteria of like balancing cost and value, going back to the metrics selection framework, make sure that you are having the right evaluation for these three pillars in mind so that you are able to make that decision easily. And the third one is also planning for scale. As your application is going to evolve and like gets used like mult millions of times, making making sure that your metrics are okay to scale or like, you know, using a smaller model or

**[1:23:02](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=4982s)**

like a refined model to get this at a lower cost is extremely important. And the fourth part is closing the feedback loop. As your product is doing more interactions with the customers, making sure that you are learning from them and closing the loop by actually building new data sets or metrics that is going to actually make sure that the same kind of mistakes is not repeated in the future. These four are like very key key categories to think about on how do you actually come up with a production monitoring strategy and use it for

**[1:23:32](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5012s)**

later. So these are the key takeaways in this chapter. We talked about smart filtering, understanding how do you flag conversations. Sometimes it could be just pure business logic and sometimes it could be explicit implicit user signals. And once you have these things, can you identify what are the signals that I need to immediately squash as the user is interacting with the product? And that comes into the area of guardrails and flywheels. And the third one is about continuous discovery where you have this cyclic loop that you are deployed or like the processes in place

**[1:24:03](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5043s)**

so that as your application does more interactions, you have gained more knowledge about the domain, about the customers and all about the shortcomings of your application so that you're able to improve the quality of the product. And this is where the real the real improvements can be seen and then clearly distinguishes your product from something that is like built very short-sightedly. So in the next chapter, we will be talking about the complete evaluation process or the complete identity from going from what we thought

**[1:24:34](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5074s)**

about like, you know, the evaluation frameworks and offline data sets and things like that to the production monitoring and how all of this ties together. Welcome to the chapter eight in AI valves for everyone course. In this chapter, we'll tie together everything that we've learned in the previous chapters about different faces and form a comprehensive picture, a picture on what the complete evaluation process looks like. So let's dive right into it. So if you see broad themes until now in chapters that we discussed, we are seeing two different phases. One is a pre-deployment phase and a list of

**[1:25:04](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5104s)**

things that we want to do and one is the production phase. Think of these two as like the very distinctive phases of the product development and the kind of responsibilities and the metrics that you build explicitly identify in solving these particular goals. And let's examine what they actually mean. Like in the pre-deployment phase, you are essentially building confidence that before the users interact, you are acting as a pseudo user formulating what the users might use your product for and making sure you are like doing well in

**[1:25:34](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5134s)**

those use cases. And in the phase two, which is the production, you are making sure that the product is actually doing what it's supposed to do and also you have the right checks and balances in place where if there is something going wrong, you are being notified of that. So to understand this idea better, let's imagine the cases of what a product looks like if you don't actually do any of this. So if you don't implement phase one or phase two, then your product is similar to like say wipe coding something with a basic prompt and then like shipping it right to the user. You haven't tested out yourself whether the

**[1:26:05](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5165s)**

product is actually working or you just have like this collection of prompts which just like are meant to work for every user. Now, let's say if you did phase one and did not do phase two, what does it look like? So if you completed phase one, you know that your product is supposed to work for this particular set of use cases and you deployed the product to production and then you stopped caring about it. You are not caring about user feedback. You're not caring about any missteps the product is taking in production and then you're not actually learning from what the product is doing in production so that you can improve it in further. So that is what

**[1:26:36](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5196s)**

absence of phase two will look like. So phase one and phase two are extremely important and these two combined together create this flywheel of improve product improvement. And what do we talk about phase one and phase two is the list of these seven steps where you're like understanding the context, building reference data sets and everything that we discussed in the previous chapters right until emerging issue discovery. So all of these steps together form complete deployment or like a a product improvement lifecycle and this is the reason I call this a cycle is because

**[1:27:07](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5227s)**

it's not a one and done process in the sense that you just do the phase one and phase two and you cannot call the product as complete because there's always going to be new information. There's always going to be new user behavior patterns or new use cases that you're building. So think of this more as a cycle that keeps repeating over for a certain set of features that you want to build. That is a very key distinction that it's not a traditional software where you are building a database and then deploying it and expect it to work 100% of the time. Now let's dive deep into each of these faces and what they actually means to recollect and tie down

**[1:27:38](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5258s)**

what we actually discussed in the previous chapters. For the first phase, the first thing is understanding context. This is where all the product and the business knowledge come into the play and understand what you're actually trying to and scope out the problem very well. This can imply things like, you know, identifying what who are the key stakeholders and what do you need to communicate with them for the product decision and also understanding what are the types of customers that you are either going to use your product and limiting the kind of use cases that your initial version of the product is going to solve. Once you have that nailed out,

**[1:28:09](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5289s)**

we need to build reference data sets and this is what we discussed in the earlier chapters where you are ensuring that certain behaviors can actually keep functioning in the product and these are your proxy metrics to understand whether a certain behavior has changed. For example, if you're building a customer support, you should make sure that you have a data set, for example, understanding whether it's issuing refunds in the right context. So for that, you might build a data set of negatives and positives and making sure that you're getting a good score on that data set. And this is extremely business

**[1:28:40](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5320s)**

dependent again on what your data set needs to be because it depends directly on what information you've gathered from step one, which is understanding context. Now, the step three is implementing metrics. This is the evaluation metrics that we talked about again in the earlier chapters. Basically, there are multiple classes of evaluation metrics which kind of summarize and explain the context that you've gained until now and how do you assess whether your product is going to do well on the data sets that you've built until now. So that is

**[1:29:11](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5351s)**

the idea of implementing this offline metrics where you are asserting that importance. So at the end of this, you have a comprehensive knowledge or like artifacts that dictate your product's intention as well as making sure that you have the right set of scales in mind which are measuring your product's effectiveness in the scenarios. So once we do that, we can go to the phase two, which is actually deploying your product in production and then you see that actually, okay, my product is in production, it's doing things that I expected to do, but then you also start

**[1:29:42](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5382s)**

realizing that there are a lot of cases that you haven't thought of. And this is extremely common, especially in deploying like machine learning and AI products. But the key idea is to approach this in a step by step by step process so that you are laying the groundwork to actually improve your product overall. So in this, the first part is log filtering that we discussed earlier, where we are understanding what kind of interactions do I need to actually log so that I can go back and analyze it in the background. And then

**[1:30:12](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5412s)**

there's also metric selection. And this metric selection is different from the metrics that we talked about in the phase one. In the phase one, these are more similar to offline metrics, which are more suitable for analyzing complex scenarios. And the metric selection here is not evaluating the interaction alone based on the offline metrics, but it's also subtly gauging for like user uh conversation signals or like just user the product usability signals and things like that. And once you have those metrics, you also need to implement guardrails and flywheels. And why do we

**[1:30:43](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5443s)**

talk about guardrails and flywheels together? It's because in guardrails, you are essentially identifying what are the harmful behaviors of the product that you cannot let go to the customer at any cost. So these need online checks and which are like cheap and simple to implement. And then you have these guardrails in place so that your product is behaving well within its limits. And the same time flywheel, because these are very similar kind of checks which understand whether an interaction is going well or not, but in a much deeper

**[1:31:13](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5473s)**

level. So you have time for running this analysis on understanding error patterns, doing pattern analysis and things like that. So the flywheel becomes that you identify this new error patterns and then like feed them back to your product development process via offline metrics, evaluation data sets and gathering more context. And this is the seventh part that we discussed about issue discovery. So all of this combined together make sure that once you're deployed the product in production, you actually keep learning from it and channel the right

**[1:31:44](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5504s)**

information back to phase one. So a continuous loop of phase one and phase two is what actually keeps your product evolving as time passes by. Now the key principles again to follow through all of these steps are to start simple and only incrementally build. Do not come up with like an extensive set of metrics and complex LLM judges with reasoning models that are running on high juice. Just because like your product use case is simple, more often than not in many of the products that we've built and we've seen other successful companies

**[1:32:15](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5535s)**

built, it's always like starting simple, really focusing on what is the problem that you're trying to solve for the customer and working backwards from there. So that is uh the first key principle. Other ones are focusing on context and embracing the evolution. So the reason we keep emphasizing this loop or this continuous iterative process of improvement is that change is inevitable and we basically need to be prepared for understanding how your product is evolving rather than making sure that you did 100% of the groundwork first and

**[1:32:45](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5565s)**

then developing the model. And once all of this is in place, like making sure that you are connecting the loop to facilitate this kind of improvement is extremely important and that is essentially like all the process is about. So this is what we're talking about, this loop of going from build to test, which is your offline testing with evaluation process and metrics, and then learning from your production and then expanding your data set so that you continuously keep improving your model, not because of like any new feature you're adding, but making sure that you

**[1:33:17](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5597s)**

are actually putting in the hours to identify different edge cases and safeguarding your product against them, even getting signal in like new kinds of interactions. So this is essentially very important for like building AI products. So the key takeaways in this module that we discussed right now is always follow a two-phase approach where you are separating what happens in production versus what happens in offline, so that you have a distinction of what kind of metrics to use in which scenario. And the second one is seven clear steps that we talked about, which form this nice little loop of product improvement.

**[1:33:49](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5629s)**

And again, a key emphasis on this is just because it's a flywheel, it's not automated. A lot of product thinking, a lot of engineering mindset goes this in actually making this loop happen. But the idea is to have the right set of constructs in place so that you can close this loop instead of bouncing back and forth. And finally, never complete is what we keep talking about. AI products are never one and done. You can deploy them as long as you care about customer engagement quality, you need to keep iterating upon this and build an

**[1:34:19](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5659s)**

effective product. In the next chapter, we will be talking about common misconceptions in each of these phases and what exactly do we need to address them and how those misconceptions creep in and how do you be more mindful of like not letting that affect your product. Welcome to chapter nine in the AI Wells for everyone course. So in this chapter, as discussed earlier, we'll be talking about common misconceptions and this widespread notions of what it takes to build a successful AI product, which are actually quite often debunked because of like their failures to solve

**[1:34:50](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5690s)**

certain cases. So firstly, let's talk about some basic foundational misconceptions that you might come across in different places. The first one that we hear often is benchmarks predict may product success. Now there is a growing understanding that this is not always true, but at the same time, like there is a vast majority of folks who want to pick a model or pick the right architecture for essentially solving based on the benchmarks that the model solves, right? So benchmarks are only describing the ability of the model to perform on a

**[1:35:20](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5720s)**

certain set of use cases, which kind of give you a good idea of like when to choose what kind of category of models, but not the exact one. Lot of additional work needs to be done to define your own benchmarks or your own evaluation data sets or production monitoring or whatever based on your business context. That is extremely important in building these products and benchmarks alone don't determine which model exactly works best in your use case. And the second foundational misconception is about engineers being able to write evaluations or even just

**[1:35:51](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5751s)**

single functionality or single job profile being able to write evaluations. Remember that evaluations are the kind of metrics that you design is essentially going back to a first principles methodology that it defines what your product needs to do and it defines uh what are the metrics that you can gather when your product does something unintended. So this is a big branch of things and it needs collaboration of multiple domain experts and product teams and engineers coming together and sitting assessing what the product needs to do and then coming up

**[1:36:22](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5782s)**

with this. So single job profile is not able to like achieve this very effectively. And the third foundational misconception is about evaluation being a one-time setup. As we kept repeating in the previous chapters, evaluation or just the product flywheel that you're talking about is not a one and done process that you defined some basic criteria and like everything will keep working. We discussed in the earlier chapters why this is not the case because user behavior changes, new model gets launched with capabilities,

**[1:36:52](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5812s)**

sometimes impacting the previous capabilities which you need to be careful about. Use cases evolve like you are no longer restricted to one use case, you want to like expand the product into more use cases. So as the world is changing around you and the product is evolving, evaluation also needs to keep evolving with it and the production monitoring too. So all of these are extremely important and the right mindset to start off when you're building an AI product. So let's split this up into further misconceptions that you might hear in multiple places. So firstly in the

**[1:37:22](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5842s)**

pre-deployment and this is all the evaluation stories that you keep hearing about. Some we see teams doing mistakes is about needing comprehensive coverage. You can think of this similar to passing like you know unit tests or maintaining code coverage for like 98, 99% of the code. While this is uh maybe desired in some cases, most of the cases this is actually not required because ideal scenario is that you kind of have an estimate of what the users might want and as long as you're passing some

**[1:37:52](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5872s)**

meaningful threshold and you're able to go to the users, that is going to teach more like iterating fast is going to teach more about what your product needs to do rather than achieving the best score on your evaluation data set. So this is a common misconception that you need to avoid. And the second one is about code metrics aren't sophisticated enough. We all know that LLMs are super capable of like, you know, analyzing complex paragraphs or complex reasoning steps and then arriving at the answer. And you might think that to analyze

**[1:38:22](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5902s)**

something so as powerful, I also need something as powerful to judge it, which is basically the point of LLM judges. So there's a spectrum of people who are on the most extreme that code metrics don't do much, but in a lot of cases, simple code metrics actually give you a lot of information on what are the things that the model's final output needs to provide. So do not ignore them. Kind of explore them and understand whether they're relevant for your use case. And most of the times there are at least like one or two metrics that are useful, especially in the offline pre-deployment

**[1:38:52](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5932s)**

phase. And on the other extreme of metrics are folks who want to build LLM judges are like for everything. So LLM judges are hard to build for multiple reasons like we discussed in the chapters. But the key idea is you need to invest the right amount of human effort into building an LLM judge once you get confidence that that is extremely important for your product success. If you don't know that or if there is uncertainty in that, there is always a good middle ground to find where you can actually do some work

**[1:39:23](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5963s)**

to find this LLM judges, build this LLM judges and evaluate a product. And after gaining a reasonable performance, just go to the production and identify and learn more there. The key reason is this, right? Many products evolve and they don't like, you know, get everything right on the first time. So it's more about setting yourself up for those kind of evolution processes improving over time. And this is the same thing for the detailed criteria as LLM judges. This is more of building LLM judges as best practices, making sure that your LLM judges are focused on like

**[1:39:53](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=5993s)**

certain aspects of evaluation and not expecting like to build like one judge to rule them all kind of scenario. Now let's talk more about the production phase, which is the phase two that we talked One key idea that you need to be understanding is that this is very different from pre deployment phase where you have time and resources and also the ability to examine things. So in production, this is what you exactly lack, but also you can't completely like, you know, fly blind and not know what your product is doing. So this is

**[1:40:23](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6023s)**

where all the common misconceptions come in, that you need to evaluate every trace in production and don't be like a control freak who needs to understand every each evaluate each other's conversations. You need to build right metrics and right kind of log filtering in place so that you are getting flying the right kind of conversations and those are the ones we are like, you know, going back and evaluating. So that's extremely important. And then there's also this idea of because production is extremely high like the bar needs to be maintained high. I need a lot of metrics to decide

**[1:40:54](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6054s)**

whether my product is doing the right thing or not. Sometimes it's useful, but again, this is also backed the first principles discussion that there aren't many cases where you need like dozens and dozens of metrics. It's always good to start with like five to six metrics that are showing you what your product is doing from a user's behavior and also like from the conversations behavior and then work backward from there if you need to add more to identify like a certain category of things. This comes into the new problem discovery phase. And the other things that we need to understand

**[1:41:25](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6085s)**

like whether online is always better. And what we mean by that is there is a scenario where you can get into that. Okay, I'm seeing too many problems with my product. I'm going to put as many metrics as I can into the online. I can afford to pay the cost and then let me let the model give the best solution to the user, right? It works especially when your traffic is low and once your application gets popular and like, you know, everybody wants to use your app, you really need to understand what to cut down. And it's really hard to identify what to cut down

**[1:41:55](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6115s)**

if you haven't built it up incrementally. So that is like a good understanding of like, okay, what do I absolutely need for judging my online product behavior and then work quite forward from that so you can cut down the newer or like redundant metrics that were added. And this is another popular misconception that is I think probably going on for the last like one or two months is this industry divide or dichotomy of like evals versus AB testing. If you fundamentally think of

**[1:42:25](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6145s)**

these two processes, you are essentially trying to measure whether your product is doing the right thing or if it's not doing the right thing, is it giving me signals to again improve the product later? So in the evals world, essentially you are doing things which are the pre-deployment phase where you are understanding whether like uh known patterns are occurring in the real world and then running from that. The idea of AV testing is not a typical but like a traditional product uh testing behavior where you are kind of serving different

**[1:42:56](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6176s)**

modes of the product to different groups of users and identifying whether your production metrics are varying and if they are varying, then actually you move to the better variant. So what an example of this looks like? For example, if you're building ChatGPT and you want to test out a new conversational tone with the user. Now, no matter how many evaluations data sets you built, you can only gauge the interest of the people on this new mode based on the number of people you get to talk to, right? So what you can actually do is try out

**[1:43:26](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6206s)**

this new prompt on a subsection of users and then see whether their uh production metrics are improving. Things like if the users with the new prompt are upvoting more frequently or if they're regenerating the response because they don't like it or even so as to making sure that if the user stopped using the product or started using the product way more, all of these are signals that you want to capture and there's no way it could have been tested with evaluation data sets. So this is a false dichotomy that you come across many places that evals can solve everything or AB testing

**[1:43:57](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6237s)**

can solve everything. What fundamentally we are trying to do as product builders is making sure you're picking the best parts out of these two and focusing on the problem to solve so that you pick the right tool in these cases. I guess we talked about a bunch of these misconceptions and you might have the question of like, oh, if these misconceptions are so easy to identify, why do they keep persisting? A lot of it is a mixture of the tool marketing that you see and the the social media which kind of amplifies experiences or. Now, given we talked about a lot of

**[1:44:27](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6267s)**

these misconceptions, a simple question can come to mind that, okay, given that these are misconceptions, why do they even like persist and shouldn't they be debunked very quickly? There are multiple factors for why this is the case. Firstly, the AI product building and the space of evaluation and monitoring is extremely new and the field is increasing in terms of capabilities and the kind of model behavior very frequently that many things that worked like say one year ago are like obsolete now and we need a continuously evolving way of doing this.

**[1:44:57](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6297s)**

So this kind of leaves a gap where different kinds of marketing like tool marketing or procedural marketing like evals and everything kind of things can come and pitch in as a solution or a one-shot solution for your problems, whereas in reality like every tool will fall short of it if you are not understanding your problem deep enough. So essentially that is extremely important to making sure that you are focusing on the problem and again like working backwards from there given all of these tools in your arsenal and picking up the right one. And also the

**[1:45:28](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6328s)**

another side of like issue is that success stories are not well publicized in the sense that any successful agent that you're seeing out there don't have like a clear understanding of like this is a practice that we built and this needs to be followed by everybody because there are like so much work going on in like, you know, domain specific agents and this broad general use agents and then multi-modal agents and the deep research agents. Different methodology works for different kinds of products that you're building. So essentially identifying that what worked

**[1:45:59](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6359s)**

for your use case and like publicizing that is going to do of more help in like getting rid of this misconceptions. So the right mindset we recommend is to basically start simple and then evolve slowly and this is a theme that we kept repeating over and over, that the whole point of this course is not that you are going to succeed by just like applying the lessons from here, but you're going to get into the right mindset of what needs to be applied and then like keep repeating that process over and over. Making sure this and another key ingredient of like getting success here

**[1:46:29](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6389s)**

is identifying the right context, which means are you providing your product with the right information and are you building the right set of artifacts that gather the knowledge across multiple domain experts and plugging them into evaluation data sets or production metrics and things like that. So these are like very important or unsaid factors that contribute to actually building a successful AI product out there. So the key takeaways from this chapter to summarize the benchmarks and essentially there are

**[1:47:00](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6420s)**

like a lot of benchmarks for different use cases. They should act as a guiding path but not the ultimate decider in choosing the model to use or like what kind of product to adopt to. And simple often like, you know, wins in the sense that because this field is new and because the product that you're building is new and your customers are going to interact with unexpected ways, kind of believe more in the process of iteration rather than getting it right in the first shot. And combine this with preparing for evolution is really important because

**[1:47:30](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6450s)**

you are only learning or building the best product out there as you are learning from your customers. And only when you have those right set of constructs in place, you can actually gain advantage by being out there for most of the time. So this is the end of the chapter and we recommend going back to our course on the website and reading through the glossary so that if there are any terms that you are actually missing or like not getting the right context, you can keep a tab open on the side and then use that as a reference as we are talking about different things.

**[1:48:00](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6480s)**

Like for example, production monitoring and what is AB testing? All of them, reading them from the first principles is useful in identifying the context in which we are discussing that and then like, you know, gaining this knowledge better. &gt;&gt; Hi everybody, I'm Laurie, head of developer relations at Arize Now that you've learned all about evals in theory, we thought it would be useful to demonstrate how they work in practice. To that end, we're going to be doing a series of three quick videos. The first will cover basic observability, capturing traces, inspecting them, and understanding what

**[1:48:30](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6510s)**

they mean. The second will take a set of traces and use them to create an actual evaluation, a test of whether the traces are good or bad. In the final one, we'll run experiments. We'll take some traces and create a dataset, and then attempt to improve the performance of our app by measuring the success of whether our evaluations improve or not. So let's dive in. Here we've got a series of three simple Python files that are going to follow our three videos. This is In this first one, we are going

**[1:49:01](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6541s)**

to create a CrewAI agent and then run it to collect some traces into our Phoenix application. So you can see some basic boilerplate here. We're loading our .env file, which contains a whole bunch of API keys, OpenAI, for Arize Phoenix and for Serper. Serper is a tool that we're going to use that our agent is going to use to search the web to get additional information as part of its research. Once we've got the boilerplate out of

**[1:49:32](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6572s)**

the way, we go to the instrumentation itself. We're importing register from phoenix.otel and all we do is these two lines of code. We import register and then we call register with a project name and set auto instrument is equal to true. This works because the CrewAI framework is already fully instrumented and ready to work with Arize Phoenix. It is not the only framework that that's true of. We support lots of frameworks, including LangChain, LangGraph,

**[1:50:02](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6602s)**

LlamaIndex, Mastra, Vercel AI, Haystack, and many more. But in this case, we're going to be doing a CrewAI agent. So I'm just going to do a super quick explanation of what CrewAI is doing here. CrewAI works by creating an agent out of a series sub agents, each of which have a task. So we are instantiating the Serper dev tool here, and then we're creating a financial research analyst agent with the goal of gathering up-to-date financial data and a very thin backstory. It's allowed to iterate at

**[1:50:33](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6633s)**

least twice and it's allowed to use the search tool. We are creating a second agent here called the financial report writer, whose job is to take the research from the first agent and summarize the research into clear actionable insights. We have given it max iterations of two and both of them have it is allowed to delegate, which means that it's allowed to ask the other agent for research. The actual tasks that we are going to give to our agents are to do some

**[1:51:04](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6664s)**

research with a specific focus and to write a report based on the research. So these tasks match very closely to what it is that the agents are good at doing. And then in CrewAI, what you do is you take your agents and your tasks and you assemble them into a crew. So here we're giving it the agents, we're giving it the tasks and we told it to be verbose. Now get we can assemble our input. We're saying that the tickers should be the

**[1:51:35](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6695s)**

Tesla app, the Tesla company, and the focus should be financial analysis and market outlook. Then we call result with crew kickoff. That is just how you run any CrewAI agent. We're not doing anything special, but because it's being instrumented at the top with Phoenix, it's going to automatically send traces to Phoenix. So let's go over to Phoenix and see what we've got. You can see in my Phoenix space, I have a bunch of traces and one

**[1:52:06](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6726s)**

of them is called CrewAI tracing quick start. Why is it called that? Because that is what we sent it as when we registered it. The act of sending traces with a specific project name is what creates that project inside of Phoenix. I've done all of the work of setting up my Phoenix space for you and also setting up my API keys. But if you were starting from scratch, you would just go to app.phoenix.arize.com and you would get your API key by

**[1:52:37](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6757s)**

generating one here. So let's look at CrewAI tracing. I've already run this, so there are a bunch of traces in here, but here is the one that we would have just run, which is the Tesla. You can see in the overall view that you can see whether or not traces ran successfully, what they're called, the input and output that they had. But you get the reels and you also get some summary data, like how many traces you got, how much the total LLM calls in your traces cost you, and the latency of those calls.

**[1:53:07](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6787s)**

If you click in, you get a lot more information. So you get the cost and the latency. We'll talk about completeness in the second video. And you get a full graph of everything that your crew did. So you see that the crew was created. You see that the financial research analyst was executed. It executed the task that required it to call with a prompt.

**[1:53:37](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6817s)**

The prompt spurred some tool usage. The tool usage got some data back from the tool. It then took that information and decided that it was going to get run again, get some more data with a second tool use, and then it returned the final output with the data that it received from its search of the web. Then the report writer executed. You can see the task creation and you can see the report writer takes all of this information that it just got and it

**[1:54:07](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6847s)**

generates a final answer, which is the report that we asked for. That is all there is to cover in this video. In the next video, we are going to take this set of traces and run actual evaluations on them. Welcome back to part two. In this video, we're going to take a set of traces and use them to create an actual evaluation, a test of whether or not the agent was behaving well or not in the actual run. And let's dive straight into that. We're

**[1:54:37](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6877s)**

going to be using our second file here. It has all the same boilerplate that the previous file had, and it has the same registration. It also has the exact same crew that we had before. So you can see the researcher, the writer, the tasks, the crew. What's different is that this time we are going to create extra data by running a whole bunch of test queries. So you can see a list of 10 or so companies and different focus areas that

**[1:55:08](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6908s)**

they have been told to focus on. So comparative financial analysis, financial health and viability, dividend yield and stability, that kind of stuff. Including one with multiple tickers and big tech comparison and market outlook. We then run all of those and then using that data, we're going to run an evaluation. To do that, we need to create an LLM as a judge. You learned all about these. So an LLM as a judge starts with a prompt that tells the LLM what it's judging uh and how to judge

**[1:55:38](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6938s)**

it. So this is our basic prompt. We've got two special variables in this prompt that the Phoenix software is going to insert for us. One is what the user requested and one is what the user got back out. And then here are the rubrics that Phoenix is going to use, the LLM as a judge is going to use to decide whether or not the report was complete. So we've asked for ticker coverage, we've asked for whether or not it really

**[1:56:09](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6969s)**

focused on the things that it was asked to focus on. We've asked for financial data requirements. We've asked that it be in-depth and that there's be a comparison if multiple tickers were specified. We've also given it some counter examples with if stuff is specifically missing or failed, then it should consider the report incomplete. Now that we've uh come up with this prompt, we have to turn it into an actual evaluator. So we're going to get the Phoenix client

**[1:56:39](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=6999s)**

and download our spans. So this is the same name as the project that we logged everything to in the first place, the CrewAI tracing quickstart. And that is the data that our evaluation is going to run against. We also need an LLM to be the LLM as a judge, so we're going to use GPT-4o. And we're going to create a completeness evaluator. We're giving our metric that this evaluator, that this LLM as a judge will generate. We're going to call it completeness. We could have called it

**[1:57:10](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7030s)**

anything, but completeness is what we've decided that it will be. This is the prompt that we just created up there. We're going to use the LLM that we just instantiated, and we're going to give it two choices. It can either decide that the report is complete with a 1.0 score or incomplete with a zero score. With that in place, we can now evaluate our dataframe. So we give it the spans that we just retrieved. We give it the completeness evaluator that we just created. Once we've done that, we have to do one extra step, which is to send it back to

**[1:57:40](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7060s)**

Phoenix so that we can look at it. So we get the two annotation dataframe. We take our dataframe and we send it back to Phoenix. Let's see what that looks like in Phoenix. This is where the completeness scores come from that you saw in our earlier video. You can see here is the original time that we ran it in our first file and the additional 11 times that we ran it outside of that in our evaluation.

**[1:58:10](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7090s)**

And here are the results of the evaluation. You can see the annotations contains any kind of annotations that we send back. In this case, we only sent back one, and it was completeness. And you can see that some of our traces get a 0.0 score. We can click into our and see the annotations. You can see who did the annotation, what label it gave them, what score it gave them. But most interestingly, you can get an explanation. An LLM doesn't just give a one or zero

**[1:58:43](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7123s)**

score, it gives an in-depth explanation of what exactly went wrong. So relative to ticker coverage, it said that that was okay. Focus area was addressed, but it said that the on the comparison requirement, the analyst analysis includes comparisons in revenue, profit margins and key metrics. While there is comparison, it lacks an explicit statement of which company performs better. So it said that it failed on a couple of points and therefore it gave it a failing score.

**[1:59:13](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7153s)**

A successful resolution, on the other hand, has a different explanation. The report covers the single ticker mentioned and addresses the two specific focus areas, latest developments, etc. It says that this was fine. And that's all there is to it. We now have an overall look at our app's performance. You can see that the completeness scored correctly 50% of the time and incomplete 50% of the time. So this app has room to grow. In the next video, we are going to

**[1:59:45](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7185s)**

run experiments and see how we can actually improve that performance. Welcome back to the third and final video in our practical guide to running evals. Here we're going to create a dataset and then attempt to improve the performance of our app by modifying the app and measuring whether our evaluation scores improve or not with our modification. So the first thing that we need to do is we need to create a dataset to work with. What we're going to do is we're going to create a dataset that is just the places where our app failed because

**[2:00:16](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7216s)**

that's where we want to uh focus. So the one way that you do that is I'm just looking at these completeness scores and I'm clicking on the ones where it failed. There are six of them. Uh and then I I click add to dataset. If I don't have a dataset that I want to add it to, I can create a dataset here and then add the traces to the dataset. I can then look in datasets and experiments and I can see the dataset that I just created. The one that I'm going to be using is Python

**[2:00:46](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7246s)**

quickstart fails, which is the same set that I created earlier. You can see in the examples inside this dataset the exact things that I pulled in. You can see the input and the output and metadata about each one. To run an experiment on this dataset, we're going to have a very similar file to the previous two. Here is our boilerplate again, our registration again, our crew again, except we've made a change. In addition to the goal that we had in the previous

**[2:01:17](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7277s)**

ones, which was to gather up-to-date financial data, we've included some more specific instructions. Make sure to include more than one financial ratio such as PE or PB, news from the last six months, current stock prices. So this is a new version of the app. This is a better prompt that we think is going to be more successful in matching our rubrics. So otherwise our crew art is the same and this is the financial completeness template. This is the same

**[2:01:47](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7307s)**

LLM as a judge that we used last time. It's important that we're using the same LLM as a judge, otherwise we're not doing a true comparison of how the performance changed. We instantiated our LLM, we create our classification evaluator, and the thing that we do differently is instead of running it on our app a bunch of times to create new traces and then running it on them, we are going to pull down a dataset called Python quickstart fails, and then we're going to run the experiment on that dataset with that task and the evaluators that we gave it.

**[2:02:19](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7339s)**

So let's see what happens when we do that. The result is an a single experiment listed here in this list, and you can see that the completeness score was 0.5. This is actually pretty good. you remember, the data set is consist entirely of situations where the previous version of the application failed. So now, instead of all of them failing, only half of them are failing. So we have probably improved our application. We can click through to the

**[2:02:52](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7372s)**

individual results and we can see which ones got a completeness score of zero, so they are still failing, and which ones are getting a completeness score of one, so which ones are successful. We can then, if we wanted to, we could further iterate on our prompts and run after experiment. This is what you would be expected to do, is to run experiments over and over, and you would get a graph here of the experiments changing over time and how your performance is

**[2:03:23](https://www.youtube.com/watch?v=_4QZbz_W0_g&t=7403s)**

improving. And obviously, your goal would be steady improvement in the performance of your application. This is how you use the power of evaluations to steadily improve and optimize your application uh without having to vibe test everything. And that's it. Hopefully this was a useful introduction to the practical side of actually running evaluations using real code and real data. And I hope you

_The published recording ends mid-sentence here._
