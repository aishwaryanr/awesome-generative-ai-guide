# 6 AI engineering projects for your portfolio

**Watch:** [The Old Way of Building AI Projects Won't Get You Hired in 2027](https://www.youtube.com/watch?v=OqS8-u-cJ1I)

**Published:** December 10, 2026

**Published YouTube description:** [Read the full description](descriptions/ai-engineer-projects-2027.txt)

For each project, pick one decision you’d be comfortable defending in an interview. If you added a reranker to enterprise search, for instance, how did you know the extra latency was worth it?

**[Open the datasets, tool stacks, and evals for all 6 projects](ai-engineer-projects.md#the-6-projects)** · **[Copy the company research prompt](ai-engineer-projects.md#the-prompt-from-the-video)**

## Pick a project

| Start | Project and build notes | What to measure or explain |
|---|---|---|
| [00:52](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=52s) | [Document intelligence](ai-engineer-projects.md#project-1-document-intelligence-pipeline) | Use CUAD contracts to check precision and recall for each field. Which clauses are easiest to miss? |
| [04:53](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=293s) | [Enterprise search](ai-engineer-projects.md#project-2-enterprise-search) | Use EnterpriseRAG-Bench to separate retrieval errors from answers that ignore the evidence. |
| [08:41](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=521s) | [Conversation intelligence](ai-engineer-projects.md#project-3-conversation-intelligence-system) | Use AMI meetings to check the transcript, who said what, and who owns each action item. |
| [12:10](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=730s) | [Sovereign AI](ai-engineer-projects.md#project-4-sovereign-ai-engine) | Compare a model you host with an API on BillSum or PubMedQA. Measure quality, cost, and throughput. |
| [15:49](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=949s) | [Multi-step agent](ai-engineer-projects.md#project-5-multi-step-autonomous-agent) | Repeat customer support tasks in tau2-bench. Does the agent resolve them consistently and follow policy? |
| [18:48](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1128s) | [Work backwards from a company](ai-engineer-projects.md#project-6-working-backwards) | Find a problem in a job listing or engineering post, choose a public dataset, and define what success would look like. |

## Resources

- [Dataset papers and sources](ai-engineer-projects.md#sources) for the six builds.
- [Kiriti’s resume walkthrough](become-an-ai-engineer.md) covers how to describe the result and your contribution.
- [9 AI engineering interview questions](ai-engineering-interview-questions.md) to practice explaining your decisions.

## Transcript

_Full English auto-captions from the published video, lightly cleaned for names and technical terms. Each timestamp opens the video at that point._

**[00:00](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=0s)**

If you're applying for AI engineering roles today, then listing a bunch of keywords like RAG, agents, and MCP on your resume and building out starter projects unfortunately isn't enough to get you hired. To stand out in today's job market, your projects have to show the decisions you made, the architecture trade-offs, and whether what you've built is similar to what companies are shipping today. I've interviewed over 300 AI engineers during my [music] time as a tech lead at AWS and for my own startup as well, and these are the projects I wish I had seen on resumes.

**[00:32](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=32s)**

[music] Now, this isn't yet another random list. I'll be sharing six industry-relevant projects in increasing order of difficulty, give you real public datasets [music] that you can start building with, explain what to highlight on your resume, [music] and I'll also cover what interviewers might ask so that you can set yourself up to actually break into AI engineering confidently. So let's start with the first one, which is a document intelligence pipeline. According [laughter] to Gartner, somewhere between 70 to 90% of all company data is unstructured, meaning it's sitting in

**[01:02](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=62s)**

contracts, claims, invoices, and every other kind of unstructured document, and all of it has to be processed in order for them to make use of it. So what you'll build in this project is to take messy documents on one end and give out clean structured records on the other in formats like, for instance, JSON. Now, you can do this with any set of documents that you have, but I highly recommend using this dataset called [music] CUAD. You can just get started with it because it's a collection of commercial contracts that comes with

**[01:32](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=92s)**

labels so that you can measure how well you're doing. Now, here are the high-level steps you want to follow while building this. The first thing is extraction, which is getting the right fields out. You'll want to experiment with a few parsers and see which ones hold up. There are OCR style models, which is object character recognition, and there are the newer multimodal models that can take a [music] document directly and provide structured records. Now, they behave differently and they also cost different, so you want to make a call about performance cost, and you should be able to explain why you made

**[02:02](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=122s)**

that call. And if you're experimenting with the multimodal model route, you'll also learn how to prompt them well because a lot of these documents don't write anything formally. For instance, the same field shows up phrased in five different ways across five different documents, and your prompt has to survive all of that variation. And a lot of documents also carry their own vocabulary, so you'll need good context engineering skills to make sure that all of those terms are understood during the parsing phase or the extraction phase. And finally, you'll have to implement

**[02:32](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=152s)**

schema validation, which is checking if the right fields came back in the right shape and making sure that the model didn't hallucinate anything. Now, every decision that I just described, which is which parser, which model, how much context to send, where validation goes, you have to make that through the process of evals or evaluation. And remember that this whole thing of evals is going to come up in every project that we speak about because working out what to measure is a skill of its own that is one of the most in-demand skills for AI engineering today. Now, for this project, you want to take a small part

**[03:02](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=182s)**

of your data set, get the labels for it, which are pretty much the correct outputs of the correct fields, which should be the ideal output of your parsing. And you look for two metrics, which is precision and recall. These are some of the most commonly used metrics for these kind of use cases. And precision is essentially off the fields that were passed, how many were right? And recall is of the fields that were in the document, how many your system managed to pass? And you can break it down by field type or categories and all of that, right? Now, you want to spend some time here using these evals to

**[03:33](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=213s)**

understand what categories or fields were harder to pass and what kind of insights you gained because that's pretty much the kind of insights an interviewer is looking to get from you when they question you about your projects. And the insights [music] you saw and the decisions you made are also what you want to put on your resume. Things like the documents you chose, the model tradeoff you made, what categories the model did well on and which [music] it didn't, how you handled schema validation, and all of these, right? You should have answers to this as you build out your project. I hope you've been learning this video so far. I want to

**[04:04](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=244s)**

take a minute to tell you about our completely free four-week AI system design boot camp for anyone looking to get AI job ready in 2027. It's taught by my co-founder Kiriti and me, drawing on over a decade of our experience building real world AI systems at companies like OpenAI, Google, AWS and more. We'll start from the basics and work all the way up to building real world AI applications with weekly lectures, hands-on assignments, quizzes, and also a certificate of completion. It starts on December 28, 2026. You can sign up

**[04:35](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=275s)**

through the link in the description and subscribe here on YouTube for lecture updates. We are on a mission to help 1 million people get AI job ready in 2027. That is why we're taking time out of our holiday break to teach this. Please sign up below and spread the word for anybody looking to upskill in AI for 2027. Now that you can pull structured data out of a pile of documents, let's look at another problem that every company lives with, which is they're sitting on enormous amounts of internal data. Think about HR policies, support tickets, engineering documents, [music] project

**[05:06](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=306s)**

wikis, months of Slack threads, email, and all of this, right? You've probably seen it in your company too. So searching across all of this is one of the key things AI can do better instead of somebody opening five different applications in order to find the answer. And it's also quickly becoming one of the most common use cases that companies are [music] adopting, which is enterprise search. That's going to be our second project. Now, what you're essentially building is a question answering system with a citation back to the document the answer came from. One of my favorite data sets to try here is called EnterpriseRAG-Bench, which

**[05:37](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=337s)**

essentially simulates a company with synthetic internal data like Slack data, email, Jira, Confluence, etc. So it actually mimics how company data looks like. Now, the first piece here is building the ingestion system, which means taking all the documents and getting them into a format that you can actually use to search and retrieve later. And ingestion essentially has three parts to it, and you're making a decision at each one of these parts. Now, the first one is chunking, which is how you split a document before you store it. Chunking can range from very

**[06:07](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=367s)**

simple options into more complex ones, and this really depends on your data and your use case. So you want to experiment and try out a few of them. Now, the second phase is embedding, which is turning each chunk into a vector, which essentially is a list of numbers that captures what the text means so that you can search by meaning later. And the third piece is storing these vectors in a vector database. Then comes the retrieval component, and this is where you decide what kind of search you're running. You'd usually start with something as simple as keyword [music] search, which is searching based on exact terms. And then depending on your

**[06:38](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=398s)**

data, you play around with semantic search, which matches meaning or maybe hybrid search, which runs both together and combines the results, which is what most real world systems end up using. And for a lot of complex use cases, there's also this idea of reranking where you take the top retrieved [music] chunks and change their order or rerank them using a separate model. And finally, to wrap it all together, you make sure that you put in the right prompt and context engineering mechanisms to enforce citations because that's what makes it reliable in an enterprise scale system. Now, in this

**[07:09](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=429s)**

project, one additional advanced step that you can take is to actually deploy this so that somebody can use the system that you built, which means you'll also have to start thinking about latency of your system. And remember what I said in the previous project, all of these choices [music] need to be made with the right use of evals or evaluation metrics. For a RAG based system, there are typically two kinds of evals. One for the generation bit, which is with [music] the retrieved chunks, is the system able to give the right answer? And the other is the retrieval bit itself, which is were the right chunks

**[07:39](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=459s)**

retrieved? On the generation side, some commonly used metrics include factuality, which checks whether the answer is actually supported by the context that came back or whether the model filled in something out of context. And on the retrieval side, you have two metrics, context recall, which is whether the chunks you pulled back contained [music] what was needed for the answer, and context precision, which is how much of what was retrieved is relevant and whether the useful chunks ranked near the top. And in order to measure the latency, you use metrics like P95 or

**[08:09](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=489s)**

P99, which essentially just means the time that 95 or 99 out of every 100 requests came back [music] within. So it kind of tells you what your slowest users are sitting with. Now, for your resume and interviews, it's pretty much this, right? The decisions you made along the way, which include chunking, why you made them, what embedding model you picked, what vector database parameters did you look at, and what learnings you had when you had to enforce citations, and how you used all of these evals to guide the decisions you made. That's pretty much what

**[08:39](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=519s)**

interviewers are looking for. Now, remember that so far we've handled documents and text modality basically. Now, let's move to another modality that's getting super popular across companies, which is processing and generating voice. And there's a good amount of research on this. Gartner expects conversational AI to be handling more than half of all enterprise contact center volume by 2027. So you kind of know this will be a use case that companies are looking at. Which brings us to our third project, which is conversation intelligence system. So you're essentially building a system

**[09:10](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=550s)**

that takes a conversation and generates a structured summary out of it so that the decisions and action items can be processed. [music] Now, the data set you can use here is called AMI, which has 100 hours of real recorded meetings. It includes both scenario based and natural meetings. Now, how do we build this? Now, the first piece here is transcription. There are several speech to text models in the market and they behave differently, so you want to compare a few of them. The second piece is interesting and it's something that's very specific to voice,

**[09:40](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=580s)**

which is this whole idea of turning the transcript into an attributed structured record and making sure that multiple users are attributed, which is this whole area of diarization. Now, a lot of transcription models give you the words or the transcript, but they don't tell you who said what. So you need to do this process or post processing of diarization. Now, some models are advanced enough to do this on their own, but a lot of off the shelf models don't have this capability. And remember that in the enterprise, you're working with

**[10:10](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=610s)**

latency constraints as well. So you want to make sure that you account for this process. And finally, what you want to do is get a structured record from this transcript that you've gotten. Now, you could make this project more advanced by running it live, which means processing audio in chunks as it arrives. Like for instance, how ChatGPT's voice feature works like. And if you want to go a step further to make it more advanced, you can generate the summary back out as speech. That pretty much closes the loop, right? Because you've built in both directions. And those two offs

**[10:40](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=640s)**

together are pretty much what most mature voice systems are. And for these kind of systems again, you'll be looking at different kinds of evals. Typically, you'd start off with something like a word error rate on the transcript and a diarization error rate on the attribution. Then for the summary, we'll have LLM judges, which are essentially AI models that can be used to evaluate responses from another AI system. You'd end up writing a rubric that says what a good record or a good summary looks like. Then you'd have to calibrate your judge, which means you want to check how

**[11:10](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=670s)**

it performs against say human evaluations. And once you go real time, you'd need a second group of them, which are probably operational in nature rather than quality. And some typical operational metrics you'll be using is time to first output, which is how [music] long it takes before any output comes back. Words per second is also another metric, which is whether you're keeping pace with how fast [music] people actually talk. And then time to first audio, which is usually required if you're adding a spoken summary. Now, these are metrics which decide whether

**[11:40](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=700s)**

the thing feels natural and it can be used in real world settings. Now, let's go to how you represent this on resumes and in interviews. It's your model choices, how you handled overlapping speakers, how you evaluated something when there was no right answer, which is essentially all of these learnings [music] you have from building LLM judges and also insights around offline or batch processing versus real time processing. Those are the most important parts of the project. Now, let's go to the next project, my favorite. In every project so far, you've built with close

**[12:11](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=731s)**

source models over an In this project, you're going to build with an open source model and host them yourself. So, project four is building a sovereign AI system. This entire topic is picking up a lot of momentum in CXO circles right now. And sovereign AI essentially means running models inside the company's own infrastructure rather than depending on an external vendor. So, what we'll be building here is a summarization or a question answering system that runs on an open weight model and on your own hardware. A nice data

**[12:41](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=761s)**

set that you could start with here is called BillSum, which is US congressional bills paired with reference summaries written for them. And if you want a much harder version, there's also this data set called PubMedQA, which is [music] biomedical research questions, and it also comes with some fine tuning data that you can use in order to perform optimizations on top of your base system. Now, the build part. The first step for you is to pick an open weight model and to get a baseline. Options like Falcon 3, Gemma 4, or any other small open weight model

**[13:12](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=792s)**

in the two to four billion parameter range is something that you can run on your laptop or on a free Google Colab instance. Then you would want to run the same task through a frontier API with a good prompt, something like an OpenAI or an Anthropic or a Gemini. Now, why you want to do this is because you have two reference [music] points. The performance that your open weight model starts at and the upper bound that you're trying to achieve. And that performance gap [music] is pretty much what drives your system for the rest of the project. And usually you want to try out [music] three optimizations in order

**[13:43](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=823s)**

to improve your system. The first one is fine tuning. In terms of fine tuning, LoRA and QLoRA are some popular methods to look at [music] and they're also parameter efficient, meaning that they train a small number of extra weights instead of fine tuning the whole model, which is [music] what keeps this on hardware that's not super expensive to run. And you want to probably try both and play around. Then you can measure the performance differences based on these two [music] optimizations. Now, the second optimization you'd usually want to try is this idea of

**[14:13](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=853s)**

quantization, which means storing model weights with lesser precision so that they take up less memory. Now, remember that all models are made out of weight matrices and these weight matrices are essentially floating point numbers. In quantization, what happens is that you store lesser precision weights so that it can take up lesser space. Now, this can affect the performance, but that's pretty much what your experiment should tell you, which is when you're applying quantization, is your performance getting affected and what patterns you're noticing. Now, the third

**[14:43](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=883s)**

optimization you'd want to try, and this one's a bit advanced, [music] is this whole idea of inference optimization. Remember that building a local model that can just serve one or two requests is pretty easy, but serving 50 or 100 or thousands of requests is a completely different problem. And that's where this idea of continuous [music] batching helps, where you can group incoming requests together on the fly. And there are also optimizations around KV caching, which stores the intermediate state of the model so that it doesn't recompute everything on every new token. And since in the previous projects

**[15:14](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=914s)**

you've picked up some basics around deploying, you could deploy this one too. Now, once you've done all of these optimizations and you know how the performance has changed, you can measure different metrics [music] which are both operational as well as quality. Now, to be more specific for your resume as well as for interviews, you want to think about insights around why you decided to fine tune, what method you picked, what quantization cost you in terms of performance, and where the volume crossover sits, which is what is the volume that you need to hit in order to

**[15:44](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=944s)**

migrate from a closed source to an open source model. All right, let's go to our next project. [music] Remember that autonomous agents are a space that's moving pretty quickly as of today. Something you want to keep in mind here is that companies are deploying them very carefully and the reason is that the agent can sometimes take actions that cannot be rolled back and governance is a huge problem here. So in order to stand out, you want to pay attention exactly to that part. [music] Which is why our fifth project is multi-step autonomous agent. In this

**[16:14](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=974s)**

project, you're building an autonomous agent that works over multiple steps or turns to reach a higher order objective where it decides what to do over and over and every decision changes the ones after it. One super cool data set that you can use here is called τ-bench, which is a customer support data set. And this data set covers a few domains like retail, airline, [music] telecom, and each one has its own set of tools that is shipped along with the data set and also its own set of policy and all of that. Now, how do you go about

**[16:45](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1005s)**

building this? You'd start off with building a ReAct style agent, which is essentially an agent that loops. It reasons about what to do next, takes an action by calling a tool, [music] looks at what comes back and kind of decides again. You also give it access to tools and you need to give it a higher order goal. And in this project, logging and observability is super important. It's one of the steps that [music] become really important in order to debug. For instance, in the earlier projects, right, latency told you that the system was slow. Here, when you end up tracing

**[17:15](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1035s)**

the whole conversation, every [music] reasoning step and every tool call, you're pretty much trying to triage what is the bottleneck of this entire system, right? And when a run randomly fails somewhere in the middle, that trace is pretty much what can tell you where the bottleneck lies. And these are the kind of projects where guardrails matter more than ever and more than the earlier projects because these kind of agents can take actions on your behalf that you cannot roll back. So you want to make sure that human sign-offs are built very

**[17:45](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1065s)**

well and design the right human in the loop systems. And coming to evals, they look a little different from anything you have done so far because again, this is a multi-turn, multi-step autonomous [music] agent. And usually the kind of metrics or evals that are used here are task success rate, which is at the end of all of these turns, was the goal achieved? And also intermediate evals like tool accuracy, [music] escalation rate, which is did the agent escalate to humans as required? And another common metric that's used for multi-turn systems is this idea of pass

**[18:16](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1096s)**

at K, which is how many times did your agent achieve the goal given K different trials and K could be five, it could be 10, you can change [music] that number based on how robustly you want to test the system. Now, what is important for your resume and your interviews? It pretty much comes down to how you designed humans in the loop, what kind of evals you build, what kind of debugging insights did you have by getting the observability and the traces, what guard rails did you put in, and how deeply you understand the use case and the patterns of problems that

**[18:46](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1126s)**

you saw. All right. Now, those were really cool five projects that we built that can be useful to a lot of employers because they're heavily grounded in the kinds of problems that these companies are dealing with. The sixth project I'm going to tell you about is pretty much working backwards. Project has no name to it because it really depends on your dream companies or three or four companies that you really want to get a, you know, AI engineering role in. What you do is you pick the companies that you're targeting and you build something very specific for them. But how do you understand what companies are

**[19:17](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1157s)**

looking for? It's pretty simple [music] actually. A lot of companies that are working in the space actively publish what they're currently [music] working on. And also given a company's background and public information, you can pretty much extrapolate the kind of use cases and the kind of problems that they're dealing with. And I'm going to show you a simple prompt that you can use in order to almost reverse engineer the kind of projects that these your dream companies might be looking for, right? So this is an example prompt. You don't have to copy the same thing. You can pretty much build your own version, but I want to

**[19:48](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1188s)**

make sure that you see all of the key points. And I'll also put this prompt on my GitHub repo. So it pretty much says I'm applying to these companies. Let's say my dream companies are Palantir, Ramp, and Airbnb. And then also say that these are the roles I'm targeting for. [music] And it specifically asks the agent to go and look up the current openings for these roles. Look up what their engineering teams have published publicly, pretty much like engineering blogs, open source repos, etc. [music] And then I ask for four specific things for each company, which is from their business and job listings, work out

**[20:18](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1218s)**

which AI use cases they're mostly building right now. Be specific about the problem. Say which of the listing or business led you to each one. So you're pretty much trying to ground the agent's responses. And then also it says, identify what they've said is hard, slow or unresolved. Quote the line where they say it. If a company has published little, say so rather than filling the gap. I'm just trying to make sure that agents don't hallucinate here. And then I've also said, propose two projects per company that I can build in under two weeks. And then it pretty much says for each one, the problem it

**[20:49](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1249s)**

mirrors, what I would measure to show how it works, the one sentence I would put in an email to a hiring manager. This is a nice bonus. And then the fourth part is, for each project, share public datasets that are close to the same problem so that I can build on real data instead of theirs. For each dataset, tell me what it contains, whether it comes from labels, blah, blah, blah. So essentially this is my ask, right? And then I've found really good results doing this. Please do check it out and maybe try it for yourself. So what I've done in the prompt is to say, suggest public datasets or you can also synthetically

**[21:21](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1281s)**

generate something very similar so that you have a starting point at least. Remember, when companies are hiring, they're looking for people who are already solving problems that they would get to solve when they join the company. So it is pretty much like a bonus if they see something similar. All right, so that's about it. Those are the six projects and hopefully it's given you some good ideas on what you can build for your portfolio so that your resume can really stand out. People know that AI can generate a lot of code. What AI cannot do is handle judgment and handle

**[21:52](https://www.youtube.com/watch?v=OqS8-u-cJ1I&t=1312s)**

decision making, which is what companies are looking for right now. All right, so that's pretty much the end of my video. Do go and check out the GitHub repository because there's a lot more information about these projects there. And if you like these kinds of well-researched ideas from somebody with real experience, then do subscribe. It really helps spread the word in a world full of noise. All the very best.
