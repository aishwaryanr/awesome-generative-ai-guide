# Designing a personal AI agent that works 24/7

**Watch:** [How to Build a Personal AI Agent That Works 24/7](https://www.youtube.com/watch?v=3CxWXjuEtt4)

**Published:** November 19, 2026

**Published YouTube description:** [Read the full description](descriptions/personal-ai-agent.txt)

You’re on vacation. A client emails asking for a revised proposal by tomorrow. You’ve told your agent to watch for important requests and reach you on WhatsApp. How does it prepare the draft, find you, and wait for approval when you haven’t even opened the app?

## The 5 capabilities of Fuse

| Start | Capability | Design decision |
|---|---|---|
| [02:52](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=172s) | Personalization | Associate the request with the right account. Retrieve the preferences and past decisions that matter for this task. |
| [06:27](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=387s) | Connectivity | Use connectors to access Gmail and documents. Give the agent tools to read the thread and find the earlier proposal. |
| [09:54](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=594s) | Persistent execution | Put long jobs on a queue. Use background workers and [checkpoints](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=696s) so the task can resume after a failure. |
| [13:20](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=800s) | Proactivity | Let events, schedules, or periodic checks wake the agent. Decide separately whether this request merits an interruption. |
| [16:42](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1002s) | Communication | Map the reply on WhatsApp to the right user, task, and proposal before taking action. |

At [18:59](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1139s), check permissions and failure handling. At [20:28](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1228s), follow the full request from the incoming email to the approved send. If a worker restarts after sending the proposal, how would you keep it from sending twice?

## Resources

- [The 5-layer system design framework](ai-system-design.md) introduces the approach used here.
- [MCP hosts, clients, and servers](mcp-in-2026.md) explains how tools reach external applications.
- [NS Work notebook and application](code/ns-work-harness/README.md) shows tool permissions, approval, and persistence in a separate company example.
- [Security for AI agents](ai-agent-security.md) covers what the agent can read and do.

## Transcript

_Full English auto-captions from the published video, lightly cleaned for names and technical terms. Each timestamp opens the video at that point._

**[00:00](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=0s)**

If I asked you to design a personal AI agent like say ChatGPT Dots, Meta Muse [music] or Grokbot from scratch, what would you need beyond an LLM and a few tool calls? Remember that these aren't regular chatbots. They need to be personalized to you, [music] remember your preferences, work across your applications, and also keep running even [music] after you close the app. And unlike regular agents, they also need to proactively reach out when something needs your attention without [music] you having to ask them every time. Now, if all of this sounds complicated, let me

**[00:31](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=31s)**

tell you that it's not [music] as hard as you think. And that's exactly why I made this video. We are going to break down the system design behind personal agents, understand the architecture and the engineering decisions that go into building them. So whether you're preparing for an AI system design interview or planning to build your own competitor to muse, by the end you'll know exactly what components you need and how they all fit together. And to make this entire thing fun, I'm going to call my personal agent Fuse and we're going to build it step by step and let's assume it's a competitor for muse. If

**[01:01](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=61s)**

you're a beginner to AI system design, I've done a more beginner friendly video. Highly recommend watching that first and then coming to this video on personal agent AI system design rather than jumping here because this one will be a little more advanced. All right, let's get started. So to design something like this, we need to first gather the scope and requirements. Now, looking at products like muse, Grokbot, and dots, there are five major capabilities that we'd want our agent Fuse to support. Now, first is personalization. Fuse should remember your preferences, ongoing patterns, and

**[01:31](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=91s)**

previous interactions so that you don't have to explain everything from scratch. And the second is connectivity. It should pretty much work across applications like Gmail, calendar, Slack, and use them to get things done. Now, third is what I like to call persistent execution, which is if you give Fuse a task that takes an hour, it should continue working even after you've closed the application. Fourth is what makes personal agents very magical, which is proactivity. So Fuse shouldn't always wait for you to ask it to do something. It should wake based on schedules or events, identify things

**[02:02](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=122s)**

that need your attention, and decide whether to act. And the fifth part is multi-channel communication. You should be able to talk to Fuse through say different interfaces like Slack, WhatsApp, or voice without losing context across these channels. So now that we know what Fuse needs to do, let's start with a basic AI agent architecture and progressively add components that make it a personal agent and also make it proactive. At its core, every AI agent is pretty much a large language model or an AI model running in a loop with the ability to call tools,

**[02:32](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=152s)**

essentially using the ReAct pattern. And you can build this easily using one of these frameworks like LangGraph, OpenAI Agents SDK, etc. But that's pretty much the skeleton of our agent. On top of this, we'll be using the five requirements that we set up and understand how to build each one of these in order to make Fuse a very fun personal assistant. Okay, let's start with our first requirement, which is personalization. And in simple words, that just means how do you make sure Fuse knows who you are? How does it remember information across different conversations and basically have a nice

**[03:03](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=183s)**

profile of you so that it identifies you? Now there are two parts to implementing this. One of it is identity, the second is memory. Let's start with identity. And since we'll be deploying Fuse as a personal agent to thousands of different customers, we need to find a way for Fuse to recognize who is using it. And to do this, we can use what typical software systems do for user identification, which essentially is a authentication system and a persistent user ID so that every conversation, connected application, and memory belongs to the right person. That's pretty much the straightforward

**[03:33](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=213s)**

path and it's not very different for AI. But the second part, which is memory, is a little more involved than that because remember that LLMs inherently cannot remember your previous conversations. They only know what's available in their current context window. So we need to externally design a memory system around it. A fairly simple way to do this is through what we call as persistent files, which is the approach that's used by a lot of agents for instance like OpenClaw. And for Fuse, we can start off with three different kinds of memory. One is a user profile that stores relatively stable information

**[04:04](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=244s)**

like your preferences and ongoing projects. And then the second is a long-term memory file that can keep important decisions and facts that are worth remembering for the user. And the third can be daily memory files that record recent conversations and activity. You can have these three separate files, but how to make sure that Fuse knows what to save, what to update, and what to retrieve. Now that can be pretty much implemented by giving it a specific system prompt and also the tools to read and write these files. For example, suppose you tell Fuse I prefer meetings in the afternoon. It recognizes

**[04:36](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=276s)**

that this is a preference and saves it to the profile file. And a few weeks later, if you say something like actually mornings work better for meetings for me, Fuse should pretty much go and update the existing preferences rather than have two conflicting notes. So that's pretty much the basic idea behind memory writing and updating. Sometimes not everything important will be explicitly saved during the conversation. So some personal agents also run background memory consolidation processes and it's called as dreaming which was introduced by OpenClaw, which

**[05:06](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=306s)**

essentially is this idea which is periodically reviewing recent interactions and identifying information that's worth preserving and doing it as a background process and not doing it while you're conversing with the user. Now let's say we've implemented this simple memory system. Now imagine you've been using Fuse for about six months because you've been having a lot of fun with it. It might end up having hundreds of conversations, decisions, and project updates. And we can't load all of that into the context window whenever you ask a question, which is why some systems also implement something called as a memory retrieval. Instead of storing

**[05:37](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=337s)**

memories just in files, they can be indexed and stored as memories using embeddings similar to how you would do retrieval augmented generation or RAG, except that this is not external knowledge. This is previous experiences or memories of the user. For instance, if you go and ask Fuse what did we decide about the product launch budget last month, it can search the memory, retrieve that discussion, and use it to answer the question. So practically you can keep a small set of important preferences and active goals readily available as and retrieve detailed historical

**[06:07](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=367s)**

information only when it's relevant and store them in a vector database. Now these are the ways we address the first requirement which is personalization so Fuse can recognize its users and remember relevant information across different conversations. But remembering your preferences isn't enough if the agent can't actually work across your applications which brings us to our second requirement connectivity. Let say you're asking Fuse to prepare you for a meeting tomorrow. Now it might remember that you're working with this client but it still needs to check your calendar, search recent emails and find any

**[06:38](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=398s)**

relevant conversations and that's exactly why Fuse needs access to your applications. Now this can be enabled using three different components connectors, tools and skills and let's see how they all work together. Now first we need a way to connect Fuse to applications like Gmail, Google Calendar and Slack and those integrations are called as connectors and typically the way you would implement this is by using application APIs and OAuth so users can authorize Fuse to access specific information without sharing their passwords. For example when you connect

**[07:08](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=428s)**

Gmail Fuse's backend receives an access token with the permissions you've given it like for instance reading your emails. That token would have to be stored securely and it allows our application to communicate with Gmail on your behalf but just having a connection doesn't really mean that the model knows how to use it and that is where tools come into the picture. We essentially expose specific operations like searching emails, reading messages or creating calendar events as tools that the model can readily use. Each tool has a description and an input schema so the

**[07:38](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=458s)**

model knows the operation that it has to do and what arguments it has to pass. So when Fuse prepares you for a meeting the model might call a tool to search emails from the client, another to check your calendar and maybe another one to retrieve relevant Slack conversations and the application pretty much executes those calls and returns results to the model. Now one common question that most people end up asking at this stage is where does MCP fit in all of this? So MCP or model context protocol provides a standard way for applications to expose tools and resources to AI agents. So

**[08:09](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=489s)**

it's not inherently adding a new feature. It only standardizes the way that agents can connect to tools and can connect to external providers. So to implement your tools as well as connectors, MCP may be used and Fuse could potentially use MCP servers to discover and call tools that are exposed by different services like say Gmail, calendar and all of this. But there's also one more problem. Imagine you ask Fuse to prepare for meetings every day and you have a specific way in which you want your meeting brief and you don't want to be prompting it every day to

**[08:39](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=519s)**

make it understand what your format for meeting prep is. So skill is essentially a reusable set of instructions, sometimes with scripts or supporting resources that teaches the agent how to carry out a particular task. Now for this use case, we could create a meeting preparation skill that can tell Fuse to check the calendar, search recent client communications, review any relevant documents and then put together a briefing in the exact format that you prefer. And Fuse can also load up these relevant skills as needed. So just to summarize, we've built quite a bit.

**[09:09](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=549s)**

Here's how everything fits together so far. Connectors give Fuse access to different applications. Tools expose the operations that these connectors can perform and skills can teach Fuse how to combine these operations into useful workflows. And of course, we also need authorization checks so Fuse can only access information and execute actions that are permitted by the user. Before we move on, I have a quick request for you. If you're finding this video and any of my videos useful, please do consider subscribing. I've spent more than 10 years building AI systems in

**[09:39](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=579s)**

production and I have patents and publications in this space long before the AI hype. So you're not just listening to yet another AI influencer. Subscribing costs you nothing, but it really helps support my work and allows me to keep creating more original content. Having said that, let's move on. So where were we? Fuse can pretty much remember you and work across your applications, but that brings us to the next problem or the next feature, which is imagine you ask Fuse to research a complex topic or prepare a report that probably takes more than an hour. And what happens if you close the app, say

**[10:10](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=610s)**

halfway through? Should Fuse stop working and lose its progress? Of course not, right? That's not the experience that we want. And that brings us to our third requirement, which is persistent execution or enabling long-running agents. And in order to do this, there are three things that you'll have to design. The first is an execution environment, which is a way to save the task's progress and a way to recover when something goes wrong. And to understand this, let's just start with where Fuse actually should work. Now, one simple option is for it to run locally on your laptop or on your

**[10:40](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=640s)**

device, like what Open Cloud does. But if you design it that way, as soon as you close your laptop, it can go offline and it can't continue working, which is why it makes more sense to run it on a cloud-based system or cloud-based infrastructure where you can run the agent's service on a server using something like a virtual machine or a container. And I want you to remember here and not get confused. Just because the agent is running on a cloud container doesn't mean that the LLM is continuously running. The AI model is pretty much called whenever it needs to

**[11:11](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=671s)**

reason or decide what to do next. It's the surrounding application that keeps running all the time. Now, let's say Fuse is halfway through researching all of these companies for which you've asked to draft a report for. It's probably already searched the web, collected information about six companies, and still has four left. But then let's say something bad happens. For instance, the worker crashes. Do we really want Fuse to start the entire task from scratch? Of course not, which means we need to design for this. So this is where the idea of checkpointing comes into the picture, which is while

**[11:41](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=701s)**

designing the application, you want to periodically save the execution state of the task to a persistent storage system, including what steps are complete, what results have been collected, and what still needs to happen. And this can be easily implemented on agent frameworks like LangGraph or OpenAI SDK, which support checkpoints, or you can do it on your own from scratch using databases and workflow engines of your own. So checkpoints essentially store where a particular task left off or the intermediate output so that the agent

**[12:11](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=731s)**

can resume its work in the unexpected case that it's stopped for some reason. Now, saving progress is just one part of the problem. We also need something to actually resume the work once it comes back. For that, we can use a task queue and background workers. So when you ask Fuse to perform a long-running task, we create a job in that queue and the worker picks it up. And if that worker fails, another worker can resume the task from the last checkpoint. And you need to also do your typical software due diligence here, which is adding timeouts, retries, idempotency checks,

**[12:42](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=762s)**

etc. And an idempotency check is particularly important for agents that can take actions. Now imagine Fuse sends an email, but the worker crashes even before recording that the email was sent. When the task resumes, we don't want Fuse to send that email again, right? So we track completed operations using unique IDs and check whether an action has already succeeded before retrying it. Now after implementing all of this, Fuse can work on longer tasks, save its progress, and recover from failures even when you're not actively using the app. Okay, that's about our

**[13:13](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=793s)**

third requirement, which is persistent execution and long-running agent. But remember that one of the most magical things about personal agents like Fuse is the fact that they can proactively reach out to you when they think something is worth your time without you having to go and ask them or give them tasks. So how do we actually implement that? We will do that in our fourth requirement, which is proactivity. Now, in order to make agents proactive, there are two problems that we'll have to solve. First is how does Fuse know when to wake up without you explicitly asking it to do something? And the second part,

**[13:44](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=824s)**

which is once it's awake, how does it decide whether something is actually worth your attention? Let's start breaking down each of them. Now for the first one, there are three common ways to trigger an agent, scheduled tasks, heartbeats, and events. The simplest one is scheduled tasks. Now let's say you ask Fuse to prepare a briefing every morning at 8:00 a.m. We can use a scheduler like Cron to trigger a job at that time which gets picked up by the background workers that we built earlier. But what if you don't have a specific task in mind, which is maybe you want Fuse to just periodically check

**[14:15](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=855s)**

whether anything needs your attention based on all of the applications that you've connected to it. That is where heartbeats come into the picture. For example, every 30 minutes Fuse could wake up, check your pending tasks and calendar and decide whether there's anything that's worth looking into. Now agents like OpenClaw use this approach where periodic runs evaluate standing instructions and decide whether there's anything to report. Now the third option is event triggers. Now instead of checking every few minutes, Fuse could wake up because something actually happened in the applications that you

**[14:46](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=886s)**

connected it to. Maybe an important client replied to your email or someone rescheduled a meeting. And to implement this, we can use something like a webhook or an event subscription where the external application notifies our backend and starts a task. Now all these three approaches connect to the same execution infrastructure that we built earlier, which is the fact that a trigger creates a job and the worker picks it up. But waking up is only half the problem, right? Just because an email arrived doesn't mean Fuse should immediately interrupt you. That email might just be a marketing email which

**[15:17](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=917s)**

you don't want to be interrupted on. So how does Fuse know what it should do? Now this is where we need standing instructions and a decision engine. Let's say you've told Fuse, keep an eye on important client emails and let me know if something needs my attention. We'll have to save that as an ongoing instruction along with your preferences and any relevant schedules and triggers. When an email arrives, Fuse can use a combination of the rules and LLM reasoning to decide what should happen. For example, the rules may identify whether the sender is an important client or just a marketing email. And

**[15:47](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=947s)**

the LLM can examine the email, relevant memories, and your instructions to decide whether to prepare a response, start a task, ask for your approval, or just do nothing at all. But there's also one final piece here, which is even when something is important, it doesn't necessarily need your attention immediately or right now. For instance, imagine a client that sends an urgent request for a proposal revision, Fuse might notify you right away. But if it's a routine project update, it could save that information for your meeting briefing tomorrow. So we'd also need notification controls based on priority,

**[16:18](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=978s)**

user preferences, and also thresholds. And you should also add de-duplication so that Fuse doesn't keep sending you the same notification. So this is an important distinction that you should understand, which is the trigger system decides when Fuse wakes up, but the decision engine determines whether something needs action. And then the notification controls decide whether, when, and how you should be interrupted or the user should be interrupted. Now Fuse can proactively identify things that need your attention, but how does it reach you across different applications? That is pretty much our

**[16:49](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1009s)**

fifth requirement, which is multi-channel communication. Now let's say you're talking to Fuse on Slack during the day because Slack is what you probably use at work. You ask it to research a few companies and then it starts working on a task. And later that evening, you open WhatsApp and ask what happened to that research. Now ideally, if you should know exactly the task you're referring to even though you've switched applications. That's exactly what we have to build. And in order to do this, we need something called the communication gateway. Now think of this as a single entry point for messages

**[17:19](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1039s)**

coming from different channels, whether it's Slack, WhatsApp, a web application, or even voice. Now each of these channels will have their own API, message format, and authentication mechanisms maybe, but we need to build channel adapters that transfer incoming messages into a common format that our agent can understand. For example, a Slack message might come with a Slack user ID and a channel ID, while WhatsApp gives us a phone number and maybe conversation information. So we need to consolidate all that. Now here's another problem, right? So we can pretty much link a user's verified Slack account,

**[17:51](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1071s)**

WhatsApp number, and other connected identities to the same internal user ID in order to make sure that this is seamless. Now remember that another problem here is the fact that the user may be talking about any session, and it might be confusing for Fuse to understand which session they're talking about. Is it the one that they had on Slack or on their web application, etc., which is why we need to implement something called session management. Basically here you'd have to maintain a mapping between conversations on different channels and the corresponding sessions or the tasks in our agent system. And you'd also have to

**[18:21](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1101s)**

specifically write in the system prompt that if the reference is ambiguous, if the session ID is ambiguous, it can confirm from the user itself. So the important teaching here is the fact that you don't have to maintain completely separate agents for each of the channels. You can pretty much have a gateway that does all of this consolidation. So we have one underlying agent system which shared memory and task state and different channels through which it can interact. So that's pretty much our fifth requirement. We essentially built a communication gateway, linked entities across channels

**[18:51](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1131s)**

and introduced session routing so that Fuse can maintain continuity wherever you interact with it. And with that, we've pretty much implemented all of the five capabilities that we started with. So Fuse can pretty much remember you, connect to your applications, keep working in the background proactively, and also identify things that need your attention and communicate across different channels. However, there's a big difference between a system that works in demo and the one you trust when you're putting it in production. So before we put all of this system into production, we need to think about the

**[19:22](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1162s)**

fact that Fuse should be reliable, secure, and production ready. First, let's start with security. Now remember that Fuse has access to your personal emails, calendars, conversations, and potentially the ability to also take actions on your behalf. So we need to be very careful about what information it can access, which actions it's allowed to take, and when it needs your approval. I've actually made an entire video on AI agent security and how to enforce those boundaries and you can use the same principles to pretty much any AI system. So highly recommend checking that out. Now the second thing is

**[19:53](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1193s)**

reliability in evaluation. Now we need proper logging and tracing to understand what Fuse is doing, monitor failures, and make sure that the tasks are getting completed as expected. And more importantly, just how well Fuse is doing and whether we need to be fixing something, which is why we also need to build evals on whether it remembers the right information, makes the right kind of decisions, knows when to act, and when to not just interrupt you. And if you want to go deeper into evals and understand how they work, I have yet another video that covers everything about evals and how you can build good

**[20:23](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1223s)**

quality evals for production AI systems. So, recommend watching that as well. Now, with all of these pieces in place, let's put together our entire architecture and see how Fuse would handle a real situation from start to finish and how all of the components that we built play a part in doing so. Now, imagine you're on a vacation and an important client emails you asking for a revised proposal by tomorrow. You haven't opened Fuse or asked it to check your inbox, but an incoming email event triggers Fuse and creates a job in our task queue. Now, Fuse identifies your

**[20:54](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1254s)**

account, loads your memories and standing instructions, and also recognizes that you've asked it to monitor important client communications while you're on your vacation. And our decision engine determines that this email needs your attention right now. But before it immediately interrupts you, Fuse starts working on it. It basically uses a Gmail connector to read the conversation, retrieve the previous proposal from your documents, and uses a relevant skill to prepare a revised draft. And remember that all of this happens through our background workers with checkpoints saving progress in case something fails. Once the draft is

**[21:24](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1284s)**

ready, it replies back to you letting you know that the client had reached out and the updated proposal is ready for your review and then waits for your approval before it sends it to the client. And it uses the communication gateway to send it on your WhatsApp because you're on vacation, you're probably told it not to ping you on Slack. You pretty much review the proposal, suggest some changes, finally approve it, and Fuse maps your response to the correct task, sends the email, and updates its memory and any important decisions that it's made. And that's pretty much our entire architecture working together on one problem. So,

**[21:55](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1315s)**

Fuse pretty much proactively noticed something important, used your personal context to understand it, worked across different applications, and continued executing in the background and reached out through your preferred channel. And this is the interesting part that I want you to remember, right? We didn't really use a fundamentally new kind of AI model to build this. We just designed the right systems around it, the right application layer around it. So, that's pretty much it. This is how I would approach designing a personal AI agent like Fuse, Dots, or even our own Fuse.

**[22:25](https://www.youtube.com/watch?v=3CxWXjuEtt4&t=1345s)**

If you enjoyed this breakdown, let me know in the comments which AI system you'd want me to design next and I'll see you in the next video. Until then, all the very best.
