# 8 AI agent design patterns

**Watch:** [AI Agents: The Most Valuable Skill You Can Learn in 2027](https://www.youtube.com/watch?v=bGZ5mg6X9cU)

**Published:** December 24, 2026

**Published YouTube description:** [Read the full description](descriptions/ai-agent-design-patterns.txt)

If you already know how to turn discovery notes into a sales proposal, you can write the steps in code. If you’re investigating a failure, what you do next depends on what you just found. That difference tells you how much control to give the model.

## Choosing a pattern

| Start | Pattern | When to use it |
|---|---|---|
| [05:26](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=326s) | Prompt chaining | One step needs the previous result. Extract requirements, match them to approved offerings, then draft the proposal. |
| [06:15](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=375s) | Routing | A category determines which process runs. Let the model classify the request and let code select the branch. |
| [07:10](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=430s) | Parallelization | Independent checks can run at the same time. Combine their findings in a final review. |
| [08:18](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=498s) | Evaluator-optimizer | A reviewer can identify specific problems and the generator can revise its work against those criteria. |
| [13:03](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=783s) | ReAct | Each observation determines which tool the agent should call next. |
| [13:51](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=831s) | Plan and execute | The agent needs to track several steps and revise its plan as it learns more. |
| [16:52](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1012s) | Hierarchical agents | A supervisor can delegate an investigation and bring back the findings without carrying every intermediate result. |
| [17:55](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1075s) | Peer-to-peer agents | Specialists need to exchange findings directly and respond to each other’s work. |

At [20:01](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1201s), work through the decision in reverse. Which steps can you specify up front? Which ones depend on a result you haven’t seen yet? What would a second agent contribute, and how would you measure whether it helped?

## Resources and sources

- [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) covers the workflow patterns used in the first half.
- [ReAct](https://arxiv.org/abs/2210.03629) describes how to alternate reasoning with actions and observations.
- [NS Work notebook and application](code/ns-work-harness/README.md) includes a specialist that reviews proposed commitments.
- [10 system design cases](../interview_prep/system-design/README.md) to practice choosing an architecture.

## Transcript

_Full English auto-captions from the published video, lightly cleaned for names and technical terms. Each timestamp opens the video at that point._

**[00:00](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=0s)**

Most AI engineers today understand concepts like RAG, agents, MCP, and so on. But when they're actually asked to design an AI system, maybe during an interview or when building a production AI application, most of them struggle with one fundamental question. What design patterns should you use to put all of these concepts together [music] in a real production system? Now, knowing a bunch of concepts is one thing, but knowing how to apply them in a real architecture is a completely different challenge. So in this video, I'm going to walk you through eight of the most commonly used AI agent system

**[00:32](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=32s)**

design patterns in production applications. Now, I've spent over a decade building AI systems, including my time as a tech lead at AWS and [music] now as the CEO of LevelUp Labs, my company, where we build AI solutions for enterprise companies. And across more than 50 production deployments, I've seen these patterns come up again and again. They're literally the building [music] blocks behind most of the AI systems that we deploy in production. And instead of just explaining what these patterns are, we look at how they work, what kind of problems each one

**[01:02](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=62s)**

solves, the trade-offs involved, [music] and how to decide which of these architectures to choose. And by the end of this video, you'll have a simple framework to decide between these eight patterns and understand what fits for your [music] use case, so you're not just choosing an architecture because it just sounds impressive. All right, let's get started. Now, even before we get into these patterns, I want to introduce a framework that I've coined that you can use when designing AI systems. It's called the agency control tradeoff. It's a pretty simple concept, right? Essentially, whenever you're designing

**[01:32](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=92s)**

an AI system, you need to decide how much agency you want to give to the AI versus how much human control you want to retain as part of the system. Now, it's so easy today to build a really sophisticated AI agent, give it access to all kinds of tools, and let it make a ton of decisions completely on its own. And sure, it's pretty impressive to also say that you've built a fully automated autonomous AI system. That's not quite how it works in production. Just because you can give an AI agent complete agency or autonomy doesn't mean that should. Now, I'll tell you why that's important,

**[02:02](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=122s)**

right? Think about a customer support agent that can issue refunds without any human approval. What happens if it's not built enough trust and it starts issuing incorrect refunds? That could end up costing a company a lot of money. Or maybe think of an AI agent that is processing health insurance claims. If it's making a ton of decisions about approving or denying claims without human oversight, a mistake could have serious consequences for the people affected as well as the company that's deploying this agent. And these are exactly the kinds of things you have to think as an AI engineer or an AI builder

**[02:33](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=153s)**

that's building production AI systems. So as watchers of this video, I want you to know that the goal for a lot of companies is not to build the most autonomous agent possible. It's to give the AI enough agency or autonomy just to do its job while retaining the right amount of controls based on the stakes involved in that application. And depending on how much agency you're willing to give to the AI, we can broadly categorize AI systems into three categories. On one end of the spectrum, we have workflows which are also agentic, but then we define the steps

**[03:03](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=183s)**

and orchestration ahead of time. And by we, I mean the developers or the builders. Next, in the middle, we have autonomous agents where the model decides what to do next, which tools to call, and how to respond to what it discovers. And on the other end, we have multi-agent systems where multiple agents can coordinate towards one shared outcome. And depending on how these are designed, these systems could also introduce additional coordination and complexity tradeoffs. Now, we're going to use these three categories to organize the eight design patterns that we'll talk about today. Four workflow

**[03:34](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=214s)**

patterns, two autonomous agent patterns, and two multi-agent patterns. All right, let's start with workflows where we retain most control over the execution. Now, workflows might sound like the least exciting category, but for most company real world use cases, this is where talented engineers start. And I'll explain why that is after we've gone through all of these patterns. Now, remember that with workflows, we as builders control the orchestration. We define the steps and branches in code and use LLMs at specific points to information, classify it, or generate

**[04:04](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=244s)**

something. And you generally use a workflow when you understand the process well enough to map out these steps and possible branches well in advance. Now, many existing business processes already have defined approvals and rules, so you can pretty much map out what happens in each case before you build anything. What the model is supposed to do here is still make judgments within the step, but the application code decides what to do next, when to branch, and when to stop. This also makes it much easier to test individual steps and identify exactly where a failure happened. I hope

**[04:35](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=275s)**

you've been learning from this video so far. I want to take a minute to tell you about our completely free four-week AI system design boot camp for anyone looking to get AI job ready in 2027. It's taught by my co-founder Kiriti and me, drawing on over a decade of our experience building real world AI systems at companies like OpenAI, Google, AWS, and more. We'll start from the basics and work all the way up to building real world AI applications with weekly lectures, hands-on assignments, quizzes, and also a certificate of

**[05:05](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=305s)**

completion. It starts on December 28th, 2026. You can sign up through the link in the description and subscribe here on YouTube for lecture updates. We are on a mission to help 1 million people get AI job ready in 2027. That is why we're taking time out of our holiday break to teach this. Please sign up below and spread the word for anybody looking to upskill in AI for 2027. Now, there are four common workflow patterns that you need to know about. The first one is called prompt chaining or just chaining. So, prompt chaining breaks a larger task into a sequence of LLM calls

**[05:36](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=336s)**

where one call's output becomes the input for the next one. This is super useful when a task needs distinct stages, each with a different prompt and a job. We pretty much define that sequence in code and can add checks in between these stages. Let's take an example, right? Now, think of generating a sales proposal for a company. One LLM call can extract requirements from discovery notes. The next one can match them with approved offerings, and the last one can finally draft the proposal. Now, if the proposal goes wrong, you can pretty much inspect whether the problem started in the extraction part, the

**[06:06](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=366s)**

matching part or the drafting part. Now, prompt chaining assumes that every request goes through the same steps, but in a lot of applications, different requests need completely different handling, which is where our second pattern is useful and it's called routing. Now, routing makes sense when different types of requests need different paths through the application. You'd use this when the category of request determines which business process should run. For instance, an AI model can categorize the request and code selects the corresponding branch. So the model pretty much only decides the category and the code controls which

**[06:36](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=396s)**

path runs. And in production, you'd also define a fallback for uncertain classification so that these requests go through an appropriate review path. Maybe it could be a human escalation. Let's take an example to understand this. Think of a customer support system that could classify a request as maybe billing, shipping, returns, etc. Each one then follows a process you've already defined. Each route could maybe lead to a bunch of chains that we learned about before. Now, so far, both patterns run their steps one after the other. But when some of these steps don't depend on each other, running them in sequence just adds to your response

**[07:07](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=427s)**

time. And that is where we can think of our third pattern called parallelization. Now, you'd use parallelization where several pieces of work are independent and can happen pretty much at the same time. And the idea is that you run multiple AI model calls concurrently, each with its own job, and then collect the results or aggregate the results. Now, this is especially useful when these calls would otherwise add to your response time if done sequentially or one after the other. So the qualifying criteria here is you want to run these steps in parallel or independently. If one call

**[07:37](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=457s)**

needs another call's output, they pretty much have to run sequentially, right? You cannot do this parallelization. So you're pretty much trading a more complicated execution step for lower overall latency. Now, as usual, let's take an example. When reviewing a contract, one LLM call could analyze financial terms, another could identify legal obligations, and a third could probably flag compliance issues. Now, each of these models might have access to different tools and different systems in order to do this, but you can run them together and bring the findings into one final review. Now, since these

**[08:07](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=487s)**

checks are pretty independent, they don't need to wait on each other, although the final review does need all of their results. All right. Now, all the three patterns that we've learned so far assume that each step gets it right the first time. But what happens if the output has to meet a specific evaluation bar even before you can use it? Which brings us to our final pattern called the evaluator and optimizer loop. Now, this is pretty useful when an output needs to meet specific criteria before you can even use it. Now, one LLM call generates an output, the other evaluates

**[08:38](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=518s)**

it, and the application sends it back for revision if it fails. Now, it could be a separate AI model evaluating the output or a more deterministic check which has a certain set of criteria. Remember that we're still defining the loop in code, including what counts as a pass and how many retries to allow. Now, the confusion that most people here can have is the fact that it's very similar to chaining that we spoke about. However, it's a little different in the sense that you can define a set of loops to go back and forth between evaluating and optimizing before you get to the final state of the response. Now, example, you can draft a research

**[09:09](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=549s)**

report, check it some supported claims and ask for revisions based on the feedback. And you can also, through the application, cap the retries so that this loop doesn't run forever. And if the evaluator keeps finding the same problem, that's a useful signal to stop and involve a human rather than assuming that another retry will magically fix it. Now, before we move on, I want to really test if you understood all of these patterns and can apply it to a real world problem. Now, say you're building a system to screen job applications. It reviews the resume, the cover letter, and the portfolio, and then combines the three assessments into

**[09:40](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=580s)**

one recommendation. Which of the four patterns would you end up using? Let me know in the comments. A small hint is for you to think that the three reviews do not depend on each other and they can pretty much run at the same time. Only the final recommendation call needs all of the three results. You can pretty much combine them, and there are plenty of other workflow designs that you can end up building. Now, all of these four workflow design patterns come from an Anthropic article that I'll tag in the description below. Now, you can combine them, and there are plenty of other workflow designs that you can build on top. For instance, you could have a

**[10:10](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=610s)**

router that can select a path, several independent checks could run in parallel, and an evaluator could review the result even before it goes out. So they're pretty much building blocks. And all of these four workflow patterns are generally used in production and they come from a very popular Anthropic blog. I'm going to put it in the description below. Now, remember I told you that workflows is the place you should be starting if you're building production AI applications. Can you now see why that is? Now, it's for the simple reason that many companies really care about stakes and reliability in applications and it suits a bunch of different use

**[10:40](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=640s)**

cases. Now, think about it, right? Companies already have established business processes, rules, approvals, and all of these. And with workflows, you can see which steps ran, what decisions were made, and where something went wrong. And just having that visibility is a big deal when companies need to audit what an AI system did. So for a lot of production applications, being able to explain an action is pretty much a compliance requirement. So if you're automating something and a workflow can automate it, I would always start there. There's no reason to make the system more complicated than the

**[11:11](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=671s)**

task requires. Now, let's move to the next set of use cases or tasks where you can't really map out every step because the next action probably depends on what the AI agent or the system discovers. That is where our second category comes in, which is autonomous agents. And remember that we're also moving up the agency control spectrum. With an autonomous agent, the model can orchestrate more of its own execution. So it pretty much chooses what action to take, which tools to call, and when to continue or even stop execution. Now, what that means is the actual sequence

**[11:41](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=701s)**

of actions may be different from one run to another, even when the goal or the outcome should be looking very similar. Now, one thing you want to understand is that most autonomous agents work through something called the agent loop. In fact, all autonomous agents. So the agent pretty much takes an action, sees the result, and uses that result to decide what to do next. The result is added to its working context. So when the model is called again, it pretty much knows what has happened in the previous steps. And that is what is what gives the model room to adapt as new information comes in. So the execution

**[12:11](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=731s)**

path is pretty much decided during the on the fly instead of doing it upfront. So it keeps doing this until the task is complete or it reaches a stopping criteria. For longer tasks, the system might even summarize older context instead of carrying over everything forever. And your usual frameworks like LangGraph, OpenAI's agent SDK, etc., they give you this basic agent loop where you can pretty much define the model, the instructions, the tools it can use, and the framework is the one that executes those tools, feeds the results back, and it that pretty much repeats. And remember that you are still

**[12:42](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=762s)**

the one who decides the permissions and stopping criteria even though the model chooses its next action, but the amount of agency the model has is much higher than in workflows. Now, autonomous agents usually run this loop in two design patterns, and the difference between these two patterns pretty much comes down to whether it's doing planning before acting or it's doing planning on the flight. So these two design patterns are called ReAct and the other one is called plan and execute. So let's understand what ReAct is, which stands for reason and act. Now, in this design pattern, the model writes out its reasoning about what to do next, takes

**[13:13](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=793s)**

an action like maybe a tool call, looking up a result or doing a retrieval, and repeats it. Now, this whole idea comes from a 2022 research paper that was published by Princeton and Google. And now ReAct works well when the next step depends on what is discovered. Now, take an agent investigating maybe a production incident, right? It checks logs, notices say there's an unusual error, looks at recent deployments and follows the next clue. It doesn't need a detailed investigation plan upfront because each observation tells it where to look next. Now, this kind of a ReAct pattern works

**[13:43](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=823s)**

well for short investigations, but on longer tasks, an agent that only reacts to its last result can pretty much lose track of what it needs to finish, which is why the second design pattern comes in, which is called plan and execute. Now, in this pattern, the agent creates a plan for a larger task, works through the steps and updates the plan as needed. And the plan pretty much becomes part of what the agent tracks so that it can see what it has completed so far and what still needs attention. Think about how we humans would approach tasks ourselves, right? For smaller tasks,

**[14:14](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=854s)**

you'd probably take an action, look at the result and decide what to do next. That's the ReAct pattern. But imagine you're planning your whole day. That's a longer task with several dependencies. So you'd usually plan it out upfront, make a to-do list for yourself, I guess. Otherwise, it's very easy to forget and spend time on things that you never probably learned and you pretty much don't have an anchor of how you're spending time. And if you're a heavy Claude Code or a Codex user, you'd have probably seen this happen in action as well. When you give them large tasks, they build a to-do list for themselves and only then start executing. So

**[14:44](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=884s)**

they're pretty much using the plan and execute pattern. And like with other design patterns, remember that these both can also work together. An agent can plan a larger task and use ReAct to execute individual steps of that larger task. And you can introduce planning within the same agent loop when the task needs more structure. Now, that's six out of the eight design patterns. The last two are about multi-agent systems, which is the architecture that I would reach for the last, and I'll explain why that is, right? Now, this is something I see a lot of engineers misunderstand, so I want to first clarify it. Multiple agents is not equal to a multi-agent

**[15:16](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=916s)**

system. Both are very different things and a lot of engineers get confused. You could have about five or six agents independently working on five unrelated tasks. So those are multiple agents, but they're not necessarily part of one multi-agent system. Now, what matters when you're building a multi-agent system is whether the agents are working towards a shared outcome and whether their work is coordinated or connected. They don't have to communicate directly. A supervisor can delegate independent parts of a larger task and bring the results together. However, they need to be working towards the same outcome,

**[15:47](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=947s)**

right? If they're not talking to each other, if they're working on unrelated tasks, then it doesn't really count as a multi-agent system. And building multiple agents is pretty straightforward, but building a multi-agent system is much harder. All right. So what kind of tasks actually need a multi-agent system? Let's take an example, right? Let's say one agent could research a codebase and the other could use those findings to implement a change in the codebase. Now see how their work is connected and the information passed between them affects what happens next. Now, the reason to consider multi-agent systems is when different parts of a task need

**[16:18](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=978s)**

specialized agents, separate context or a lot of independent work. Now, I want to remind you again that do not reach for a multi-agent system until you can operationally or empirically prove that a single agent system cannot do the work. And this is just not me saying it. There's literally a lot of resources, even one from Anthropic that tells you not to use multi-agent systems prematurely because they can make the AI application a lot more complex than required because of all of the coordination tasks you have to pay between them. Having said that, there

**[16:48](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1008s)**

are two design patterns for multi-agent systems. The first one is the hierarchical pattern. Now, here you have an orchestrator or a supervisor agent that coordinates the task and delegates specific pieces of work to other agents that are called the sub-agents. Now, the supervisor decides what to delegate and what to do with the results when those sub-agents return. Now, this is almost similar to having like a manager and have a bunch of reports who report back to the manager with the results. And if you have used agents like Claude Code, Codex again, you've also probably seen this in action. You can pretty much ask them to

**[17:18](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1038s)**

spin up sub-agents to maybe research a codebase, review a piece of code or investigate a bug. And the important detail that I want you to remember here is that each sub-agent has its own instructions, tools and context. It does its work and returns the findings to the main agent. However, the main agent is still the driver of the application. And the most common reasons why this architecture is used is to keep the context of the main agent clean and also to get parallelization benefits. And this pattern is especially useful when the delegated task involves a lot of exploration because you can probably bring back a focus finding without

**[17:49](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1069s)**

filling the main agent's entire context with the whole investigation. So it's very useful in search style use cases or research style use cases. Now, the next design pattern, which is very rarely used in production, is the peer-to-peer multi-agent system where the idea is pretty much opposite of the hierarchical pattern, right? You don't have one supervisor. All agents are flat and they're allowed to communicate with each other. They have their own set of tools, context, etc. And the agents coordinate directly with one another. Now, they can also exchange results or feedback as the

**[18:20](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1100s)**

task progresses and each agent can pretty much respond to others work. This kind of pattern is generally useful when agents with different responsibilities need to exchange a lot of feedback repeatedly and it's more of an exploratory task where bringing in agents with different backgrounds and context can be super useful. For instance, consider a global company that's researching which new markets it should expand into. You could have different agents studying maybe customer demand, competitors and local regulations across dozens of countries and each of these agents might develop different opinions based on the data

**[18:51](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1131s)**

that they have seen. So they can pretty much debate with each other in order to come up with a final opinion. And doing this with a single agent might not be very helpful because each of them might have access to thousands of documents, specialized code, context, etc. And you might want each of the agents to develop a unique perspective based on the data that it's seeing rather than average out different kinds of perspectives. For instance, the demand research agent can identify a promising market and maybe the competition agent can find that a major competitor already dominates it and the regulations agent can flag

**[19:21](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1161s)**

restrictions that can make the entry expensive. Now, all of these agents can share their findings and investigate other markets together, adjusting the research as new evidence comes in. And also remember that each agent's findings influence what the others investigate next without a single supervisor that's directing each step. And like I mentioned, this pattern is extremely useful when you're doing an exploratory task where debate and bringing up diverse perspectives can really help. However, it adds an incredible amount of complexity and cost to a system just because there's so much of back and

**[19:51](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1191s)**

forth happening. So I would usually reach out to this only when required or only when the use case demands having so much of debate and back and forth. All right. Now that brings us to all of the eight patterns that are commonly used in production. And remember that you should use a multi-agent system only when a single agent empirically or operationally fails, which means you can show through your evals that a single agent is not able to perform this task or when operationally you want to paralyze something, right? In multi-agent systems, context can often get scattered, coordination becomes much

**[20:22](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1222s)**

harder and errors one agent can ripple through the others. You'll also have to do careful design around what information each agent sees, what it returns, and whether important details disappear when one agent summarizes its work for another. And also remember that agents don't have unlimited context, which means you just can't broadcast everything. Even the most sophisticated agentic systems as of today, which are coding agents like Claude Core or Codex, don't use peer-to-peer communication. They still use scoped sub-agents because hierarchical delegation keeps the coordination much easier to understand

**[20:52](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1252s)**

and trace, even when the models themselves can make unpredictable decisions. So that's pretty much the directive when you're building these systems. Build a workflow whenever you can map out the decisions well in advance. Build autonomous systems when the result of one action determines what the agent should do next, and you can give the agent a lot of autonomy to make decisions on its own to select the right execution path. Build a multi-agent system only when a single agent operationally or empirically fails. Otherwise, you're pretty much adding a

**[21:22](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1282s)**

lot of cost and debugging work without much benefit. AI systems are already pretty non-deterministic in nature because of how LLMs or AI models in general work. You don't want to be adding unnecessary complexity if the use case doesn't demand it. Remember these eight design patterns, but most importantly, before leaving this video, if there's one thing I want you to take away, it's the agency control tradeoff, which is how much autonomy to give my agent versus where should I have humans in the loop in order to make decisions, right? And where should I make the

**[21:52](https://www.youtube.com/watch?v=bGZ5mg6X9cU&t=1312s)**

process as deterministic as possible so that the agent doesn't mess up? Hope you had a lot of fun understanding these commonly used AI agent design patterns. Let me know in the comments if you have seen other design patterns and if you have use cases where we could discuss how to apply these design patterns. I will see you in the next video with more production backed experiences packaged into learning. Until then, all the very best.
