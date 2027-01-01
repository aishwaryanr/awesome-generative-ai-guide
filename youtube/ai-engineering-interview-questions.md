# 9 AI engineering interview questions

**Watch:** [Give Me 30 Minutes, I'll Give You 10+ Years of AI Engineering Knowledge](https://www.youtube.com/watch?v=bqDLbT1X9Y4)

**Published:** December 3, 2026

**Published YouTube description:** [Read the full description](descriptions/ai-engineering-interview-questions.txt)

Pause after each question and answer it out loud. Give yourself one point for each level you covered in the walkthrough, up to 27 points. For example, if an app takes 15 seconds to answer, which part of those 15 seconds would you try to reduce first?

## Practice the 9 questions

| Start | Question | Follow-up to practice |
|---|---|---|
| [01:27](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=87s) | How do you choose a model? | What examples from your product would you use to compare quality, cost, and latency? |
| [05:27](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=327s) | RAG or fine-tuning? | Does the model lack information or struggle to apply a rule even when it has the information? |
| [08:37](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=517s) | Do you need retrieval with a million-token window? | How would you test whether the model can find the decisive detail in a long input? |
| [11:14](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=674s) | How do you evaluate an open-ended answer? | What would two reviewers need to agree on before you automate the check? |
| [14:32](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=872s) | How do you debug RAG? | Did retrieval miss a relevant passage, return too much noise, or give the model evidence it ignored? |
| [17:43](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1063s) | Skill or subagent? | Does the task need reusable instructions or its own working context? |
| [20:47](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1247s) | How do you reduce latency? | Can you separate time spent on retrieval, tool calls, and generation in a trace? |
| [23:21](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1401s) | One agent or several? | What work can run independently, and what information must survive each handoff? |
| [27:05](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1625s) | How do you limit the impact of prompt injection? | Which permissions and checks still apply if the model follows an instruction in a document? |

## Resources

- [AI engineer question bank](../interview_prep/roles/ai-engineer/questions.md) · [Interview rounds](../interview_prep/roles/ai-engineer/rounds.md)
- [RAG and fine-tuning](rag-and-fine-tuning.md) · [Your first eval](ai-evals-starter-kit.md)
- [8 agent design patterns](ai-agent-design-patterns.md) · [Security for AI agents](ai-agent-security.md)

## Transcript

_Full English auto-captions from the published video, lightly cleaned for names and technical terms. Each timestamp opens the video at that point._

**[00:00](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=0s)**

I've interviewed hundreds of AI engineers, first as a tech lead at AWS and now for my own company. And there are these specific questions that about 99% of candidates can't really answer. Now some candidates get them completely wrong, but even more common are those candidates who get the textbook answers right, but they miss the deeper engineering judgment that hiring managers are actually looking for. So today I've put together nine extremely common AI engineering interview questions that most [music] candidates get wrong. And remember that these questions aren't just for AI engineers.

**[00:30](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=30s)**

They're relevant for technical PMs, [music] FDs, AI architects, and even engineering leads, essentially anyone who's trying to make decisions about building AI systems and interviews around that. For each question I'm going to walk you through three levels of answers. Now level one is the most obvious answer that any candidate would easily get. Level two is what I'd expect from a good candidate who understands the engineering tradeoffs. And level three is the bonus which is the kind of answer that would genuinely impress a hiring manager. To make this more fun for yourself, before I reveal each

**[01:00](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=60s)**

answer, pause the video and think about how you'd respond to it in an actual interview and give yourself one point for every level you covered. So there are 27 points in total and tell me your score in the comments. I want to really see if you're a top 1% AI engineer. Now we'll start with the easier questions and gradually work our way to the harder ones. And the last question is my favorite because it's about AI agent security and this is where I see a lot of the strong candidates also struggle. All right, so let's get started. Question number one. How would you choose the right AI model for your

**[01:30](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=90s)**

application? Now let's start with level one, right? Now the straightforward or the easiest answer is that you need to choose models based on different dimensions and usually candidates talk about these three dimensions. First, our primary model selection pillars like performance, cost, latency, and smaller models are generally cheaper and faster, while larger models tend to handle difficult tasks better. You need a model that makes sense for your budget and your workload. Now the second dimension is secondary pillars like context window size, task specific capabilities. For instance, is the model good at coding,

**[02:01](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=121s)**

reasoning, multimodal understanding, and whatever matters for your application? And you should also know that their popular public benchmarks and leaderboards like Arena AI or artificial analysis that help you compare different models across these primary as well as secondary pillars. Now, the third dimension is where your model runs. Open weight models can give you control over deployment and let you keep data within your own infrastructure, but you need to manage the hosting, whereas closed source API models usually need less upfront infrastructure investment. And that's pretty much everything a level

**[02:31](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=151s)**

one also would cover. Now, level two. So, a stronger candidate wouldn't stop at just shortlisting models from leaderboards. They would explain which model actually works for their application or product. Now, public benchmarks measure general capabilities, but they don't tell you whether a model handles your users in your ecosystem correctly. So, you'd have to create a reference dataset with representative inputs, expected outputs or behaviors, and some evaluation criteria for your product. Then you run your product evals on the shortlisted models that you got

**[03:02](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=182s)**

from these leaderboards, checking their responses and actual serving costs and their speed. And you might end up finding that the model topping a public leaderboard isn't your best choice at all. I've seen a lot of teams get stuck arguing about which model is smarter when the actual product failures are much more basic in nature. So, good candidates understand that a model leaderboard is useful for narrowing a bunch of models, but it doesn't replace knowing your own application. And that's the distinction that really makes candidates stand out, which is they understand the difference between model

**[03:33](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=213s)**

evals or model benchmarks and product evals and the fact that they need to build their own product evals when evaluating different models. Now, that's a level two answer. Let's go to level three. In level three, candidates also recognize about this problem called model selection help. Basically, every few weeks a new release arrives, another benchmark changes, and teams start switching models instead of building, and they spend so much time just selecting the best model for their use case. But what some of the best teams do is to establish a baseline, choose a model that meets the requirements based

**[04:04](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=244s)**

on product evals and move forward. But then they keep expanding the reference dataset with failures that are seen in production and they also keep improving their evals. Eventually, you might use a smaller model for routing and a more capable model for complex reasoning, but you also realize that change in models isn't free. Prompts, tool calls, and structured outputs can behave differently, which means you need to do the right kind of regression tests before switching. Strong candidates also understand that the real judgment is knowing when model selection deserves more attention and when the context,

**[04:35](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=275s)**

tools, and the harness around the model deserve more attention instead. All right, that was our warm-up question. The next question is one viral question. I'm sure most of you would have seen it, but the level three answer is something that I've not seen any candidate give me so far. I hope you've been learning from this video so far. I want to take a minute to tell you about our completely free four-week AI system design bootcamp for anyone looking to get AI job-ready in 2027. It's taught by my co-founder Kriti and me, drawing on over a decade of our experience building real-world AI

**[05:05](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=305s)**

systems at companies like OpenAI, Google, AWS, and more. We'll start from the basics and work all the way up to building real-world AI applications with weekly lectures, hands-on assignments, quizzes, and also a certificate of completion. It starts on December 28, 2026. You can sign up through the link in the description and subscribe here on YouTube for lecture updates. We are on a mission to help 1 million people get AI job-ready in 2027. That is why we're taking time out of our holiday break to teach this. Please sign up below and

**[05:35](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=335s)**

spread the word for anybody looking to upskill in AI for 2027. All right, so the second question, here it goes. When would you choose RAG over fine-tuning and vice versa? I'm sure you've heard of it, right? All right, let's start with level one. So RAG essentially gives a model relevant external information when answering a question, and fine-tuning changes the model by training it or by giving it extra information by changing its parameters or weights. Now, if your application relies on data that's changing constantly, RAG is a sensible starting point. However, if you want the

**[06:05](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=365s)**

model to follow a style or perform a specialized task, fine tuning might be more appropriate. So, at level one, the candidate just gives out the definitions of both. Let's go to level two. Now, a stronger candidate explains when each approach makes sense and what can go wrong. RAG, like we know, is useful when information changes frequently. You can update the knowledge base without retraining the model at all, but the system depends on retrieving the right evidence. Fine tuning can teach specialized behavior, but it needs very good examples. And when that behavior changes, you might need new training

**[06:37](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=397s)**

data and another training run, which means the cost of maintenance for fine tuning is pretty heavy. And also remember that fine tuning and RAG are not mutually exclusive. For instance, a support assistant could retrieve current product details using RAG while relying on a fine tuned model in order to follow company support procedures. All right, now let's go to level three. Now, an experienced candidate can explain why fine tuning usually should never be the first choice whenever you're building the application from ground up because it requires high quality training data and ongoing maintenance. And poor

**[07:08](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=428s)**

training can actually make a model excellent on narrow examples and maybe worse on unseen cases, which is this problem of overfitting. That's why you shouldn't simply train because fine tuning is a, you know, feature that's available to you. You'd want a specific failure pattern, enough useful examples, and a baseline that has to be beaten. And usually a lot of strong teams first try a capable model, try prompting it using RAG and doing good context engineering even before they move to fine tuning. They also use product evals to diagnose the failures properly. For

**[07:39](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=459s)**

instance, if you have missing evidence, maybe improving retrieval helps. Correct evidence, but repeated task failures is probably a case where fine tuning might help. And if you do train, these failure examples should shape your training set. You'll also have to make sure that there's a separate evaluation set to test the improvement because testing the model on the same examples it learned can give you completely misleading results. Strong candidates also understand that the reason for fine tuning is not just performance improvement. For instance, sometimes a large model can classify thousands of insurance claims every day, and it may

**[08:10](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=490s)**

be doing it well, which means your evals are actually all green. However, the question becomes, do we need that expensive model for every claim when our task is not that complex? So generally, fine tuning is done on a much smaller model on those classifications to get comparable results and for less cost per request. So fine tuning isn't really about just fixing a model based on performance. Sometimes it just lets us use a much smaller model to handle a task that does not require an extremely powerful model. Think of it, right? When your application depends on external

**[08:40](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=520s)**

documents, you still need to decide how much information to give the model directly, which brings us to our next question that kind of depends and builds on this, which is what happens when your model's context window is big enough that you might not even need retrieval. So question number three. Let's say you're building an AI application to analyze 500 pages of documents and your LLM supports a million token context window. How would you approach it? All right. At level one, you'd identify two approaches for this. You could use RAG to retrieve relevant information or

**[09:11](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=551s)**

estimate the document token count. And if everything fits, pass the whole collection directly to the LLM. So that's a level one answer, which is identifying the options you have. Now at level two, a stronger candidate would explain when to choose each and why. Now if the task requires connecting information across hundreds of documents, long context might make sense, but for focused questions about a few sections, retrieving only relevant material might be more efficient because you don't need the entire set of documents to answer questions which are based on just a few documents. Now both

**[09:42](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=582s)**

of these approaches have their costs and limitations. RAG requires an index and retrieval infrastructure, and there's possibility that it might miss evidence just because it was not retrieved correctly. Long context avoids that retrieval pipeline, but repeatedly sending hundreds of thousands of tokens can be pretty expensive. Now a useful optimization here could be prompt caching, which means if you're asking many questions about the same set of documents, supported providers can pretty much reuse the unchanged prompt content, reducing the cost of repeated queries. Now the detail that matters here is you need to be keeping the

**[10:13](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=613s)**

document prefix table and you need to put the change in question after that. Caching doesn't really guarantee the answer improves. It just changed the economics of repeatedly sending the same material. That was level two where you identify the pros and cons of both. Let's go to level three. A really good answer also recognizes a problem that shows up in real applications. And this answer can be really given by someone who's actually worked with these models and built applications. Now just because a model accepts a million tokens doesn't mean it can use every part of that input

**[10:43](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=643s)**

effectively. There's a well-known problem. There are tons of research papers on it and it's called lost in the middle, which means the correct evidence might be buried inside a long prompt and the model can still miss it. It's just an issue with a lot of different models. So you'd have to run product evals with questions requiring evidence from different parts of these documents and compare long context with RAG on those same questions, assuming that both of them are viable candidates. Now the size of a context window tells us what fits. However, it doesn't prove that the model

**[11:13](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=673s)**

can answer correctly using everything inside it. How are we doing so far? Super excited to see how many points you've gotten so far because questions are going to get a lot more complex as we keep going through this video. Okay, if you notice one common theme in all of these three questions, it's this whole idea of evals, right? Now that's exactly where our next question goes. So question number four, how would you test an AI application when most responses are free form and there's not really a single correct answer? Now let's start with level one, which is essentially candidates who can give the right definitions. Now AI applications can be

**[11:43](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=703s)**

evaluated in three main methods, which are as follows. You can use code-based checks to check valid JSON, required fields or formatting and things like that. You can use LLM judges to evaluate open-ended responses like whether a summary captures the source accurately, whether it's in the format that's required. Or finally, you can ask humans to review outputs. Now remember that human review is difficult to scale, so most products end up using either code-based checks or LLM judges or AI judges with humans handling the cases

**[12:13](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=733s)**

that require more judgment. That's a level one answer. Now let's go to level two. Now a strong candidate can explain how to decide which evals to build not just with methods exist out there and that starts with logging, tracing and error analysis. You usually take a reference data set of maybe 50 to 60 representative examples as a starting point and those shouldn't all be easy. There should be your happy path questions. It should include messy requests your users can actually make the failures you're observed and the cases were making a mistake has real

**[12:44](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=764s)**

consequences. Otherwise the judge can look impressive while your product still fails where it really matters, right? And the idea is to inspect the full execution traces which is what came in, what information was retrieved, what tools and models ran and what came out. You need to have the entire trace. Now from that data set you need to be looking for recurring failure patterns. That process is called error analysis. For instance for a summarization application maybe the model drops financial figures or it invents facts or it omits crucial details. Now using the results of that error analysis you build

**[13:14](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=794s)**

targeted product evals around those observed problems. In this example you could probably use code based checks for required fields and a carefully defined LLM judge for whether important facts were preserved. That way you're not inventing arbitrary evaluation criteria. You're learning how the product fails and then testing for those failures and those 50 60 examples that I call the reference data set are pretty much your starting point. So you're getting grounded evals not really making up something on your whim. All right, that is a level two answer. Let's go to level three. Now this is the inside that takes

**[13:44](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=824s)**

an answer to level three which is your evals might themselves need evaluation. Now suppose you build an LLM judge for the summary accuracy example, right? Just writing a clever evaluation prompt doesn't mean the judge is correct. You need to calibrate it against examples that are reviewed by humans ideally maybe domain experts and measure agreement especially when these failures can be consequential. A research paper from 2026 evaluated 42 LLM judges and found that they could agree with one another while disagreeing with human

**[14:14](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=854s)**

judgments. Think about that, right? Several AI judges agreeing doesn't necessarily mean that they're right. You need to make sure they're calibrated against what humans would prefer. So before trusting an LM judge in production, you need evidence that it reflects the judgments your users and domain experts would make. So calibration of AI judges is one insight that takes your answer from level two to level three, which is understanding what it takes to implement an AI judge and what are the practical implications. All right, I hope you're keeping track of your points so far. Let's move on to the

**[14:44](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=884s)**

next question. Question number five. Let's say your RAG system gives incorrect answers even though you know for a fact that the right documents exist in your knowledge base. How would you go about debugging it? All right, let's start with level one. First, you need to isolate whether the problem is to do with retrieval or generation because RAG is essentially two stages, retrieval and then generation. And then look at the actual chunks passed to the model. If a human could answer the question using those chunks, that means the retrieval has been done well. If not, the evidence isn't even reaching

**[15:14](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=914s)**

the model. So that's likely a retrieval problem. Now, if the evidence is there, but the answer is still wrong, you want to investigate generation. That's pretty much what a level one answer looks like. Let's go to level two. Now at level two, a strong candidate would go further and diagnose retrieval using two commonly used metrics, context recall and context precision. So context recall asks whether you retrieved all of the evidence that's needed to answer a question. But context precision asks how much of that retrieved material is actually relevant. Low recall values means missing important chunks and low

**[15:45](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=945s)**

precision values means that there's too much irrelevant context or noise that might distract the model. And these both can actually work against each other. Retrieving more chunks might improve recall while making precision worse. So those are all the insights you need to know at level two. Now let's go to level three, which impresses the hiring manager. So a stronger answer wouldn't just identify which metric is low, they'd understand which one matters for the application and what to fix with high priority. Let me give you an example to make this more concrete. For a legal research assistant, missing one decisive clause might be worse than

**[16:16](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=976s)**

retrieving a few irrelevant paragraphs. So, you would probably want to prioritize recall. You should start by inspecting retrieval filters or fetching more candidates. If that's insufficient, you can consider something like a query expansion or hybrid search. But say you're building a support assistant answering a specific policy question, there irrelevant chunks might confuse the model. And in this use case, you want to prioritize precision, which is tightening filters and probably adding re-ranking. And again, don't randomly change your embedding model or rebuild your index hoping that something works.

**[16:46](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1006s)**

Start with the simplest fix that addresses the observed failure, rerun your product evals, and check that improving one metric hasn't damaged the others. For example, changing chunking might require re-indexing your entire collection of documents, whereas correcting an overly restrictive filter might be a tiny change, which is why the order matters. Fix the easiest thing first, do your evals, only then do the complex changes. Don't change everything everywhere all at once. Now, that's the judgment I'm looking for, not just a list of RAG techniques, essentially

**[17:17](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1037s)**

prioritizing what to fix first and when to use what approach. Again, this is also a question where so many candidates just throw terms like agentic RAG, graph RAG, corrective RAG, and all of that. You really need to diagnose the problem and then see if the RAG solution is the right for that, right? All right, if you've come this far, it means you're enjoying the questions. I have a quick request for you. Please consider subscribing. It really helps my work. I've spent about 10 years building AI systems in production, and I also have patents as well as research publications in this space long before the AI hype.

**[17:48](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1068s)**

So, you're not really listening to yet another AI influencer, and subscribing really helps me continue to make original content. Having said that, let's move to the next question. We're done with five questions so far. Now, the last four questions involve agents or agentic AI. They're a little harder, but if you've been doing well so far, I'm sure you'll crack these two. So, question number six. When should you use a skill versus a sub-agent in an AI agent application? Now, level one is always the definitions, which is understanding the difference first of all. A skill essentially supplies reusable instructions and knowledge and

**[18:19](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1099s)**

sometimes even scripts to an existing agent. On the other hand, a sub-agent separately executes a delegated task and reports back to the main agent. You might use a skill to teach an agent how to generate a financial report, for example, and a sub-agent to research financial information independently. Now, that's level one, which is just explaining what these both mean and when you could use them at a high level. Let's go to level two. Now, a stronger candidate would know these two terms, which is progressive disclosure and context isolation. What does that mean? With skills, the agent initially sees a

**[18:50](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1130s)**

name and description. It loads detailed instructions only when needed instead of carrying everything in the context upfront. That's the whole point of skills. A sub-agent, on the other hand, has its own context window. That's a different mechanism from just loading a skill. A skill doesn't automatically create an independent execution context. It gives an existing agent the instructions or resources it needs. While a sub-agent can spend its own context on intermediate tasks and return a smaller result, which is the whole reason delegation really helps. To make

**[19:20](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1160s)**

it more concrete, let me take an example. Now, suppose you need to research 10 competitors. That could mean dozens of searches and hundreds of pages. A research sub-agent can do that work and return the important findings without filling the main agent's context with intermediate results. So, those are the two terms for level two. Let's go to level three. Now, this is the kind of answer that I really would love to hear. A great answer explains when sub-agents make sense beyond just context isolation. Now, the best part of sub-agents is that they don't necessarily need to use the same model

**[19:51](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1191s)**

as the main agent. Say your main agent performs complex financial analysis across different companies. Planning and comparing conclusions might need a much more capable model. However, finding documents or extracting financial figures might require much less intelligence, which means you could give those bounded tasks to sub-agents running smaller, cheaper models and reserve the stronger model for more difficult reasoning-style tasks. There's a catch here, though. Sub-agents also mean additional model calls, coordination, and handoffs. And

**[20:22](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1222s)**

sometimes important details can get lost in this. So more sub-agents don't automatically mean lower costs. You need to know which task a smaller model can handle and whether that saving justifies the coordination. Also remember that skilled sub-agents need not be mutually exclusive. A research sub-agent might itself use a skill to follow the approved research methodology for the company, and that might be a more useful answer than creating another agent for every specialized task. So they can pretty much both coexist and the sub-agent essentially has its own tools,

**[20:54](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1254s)**

context, and all of that. All right, that is a level three answer. Let's go to the next question. Question number seven. If your AI application takes 15 seconds to respond, how would you reduce the latency? Let's start with level one. Now most candidates here kind of jump to the solution by suggesting common techniques like use a smaller model, quantization, parallelize operations. Those are all reasonable ideas, but the issue here is that you're offering fixes before knowing what is slow. So let's go to level two. Now a strong candidate would inspect the execution traces and

**[21:24](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1284s)**

identify where are those 15 seconds coming from. Is it the LLM? Is it retrieval? Is it the tool call or a slow external API? If it's the API, say the API is taking eight seconds, then switching to a smaller model won't really solve the problem because half of the time is actually coming from the API. And you need to look at the sequence of operations. If an agent makes five sequential model calls, are all the five needed? Could independent steps be run concurrently or could one call be replaced with code, for instance? Then candidates should also be mentioning running of product after

**[21:55](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1315s)**

making a change. For instance, if a smaller model reduces response time from 15 seconds to maybe five seconds but starts missing crucial information, you haven't improved the application. Now the insight I'm looking for here is to say that you need to be finding the bottleneck, fix it, and verify that you haven't broken the task. And you can suggest the same solutions in level one, but having some grounding really impresses interviewers. All right, let's see the level three answer for this. Now at level three, including everything that was discussed in one and two, you'd

**[22:25](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1345s)**

understand that model latency can itself be broken into two metrics, time to first tokens and tokens generated per second. So time to first token tells you how long it takes before the response even begins. A large input context, prompt processing or waiting in a queue can increase it and you might be able to reduce unnecessary input or use prompt caching in order to reduce the time to first token. On the other hand, tokens per second tells you how quickly the remaining output appears. If that rate is low, that is when you need to consider a faster model or a smaller

**[22:55](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1375s)**

model or if the model generates unnecessary output, you can also constrain the model or adjust the reasoning effort where supported. And there's also one more practical distinction, which is actual latency versus perceived latency are two different things. Streaming might maybe let the user start reading after two seconds even if the complete answer takes about 15 seconds. So you shouldn't be just optimizing a number, you should understand what the user experiences. So the level three insight here is trying to kind of break down the problem, understand where time goes,

**[23:26](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1406s)**

understanding the different components of time and then coming up with different solutions. All right, let's go to our next question, question number eight. And this is a very popular question and it's easy to find out who knows in-depth information using this question. Now the question is, when would you choose a single agent versus a multi-agent system? And let's start with level one. And again, a level one answer is mostly definitions, which is a single agent can reason, use tools and complete several steps and a multi-agent system involves multiple agents coordinating towards a shared goal, exchanging

**[23:57](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1437s)**

information and maintaining shared context to make decisions that can influence what other agents can do next. And one common mistake I've seen a lot of candidates do is this whole idea of multi-agent systems versus multiple agents, both are not the same things. Let's take an example. You probably have separate agents for sales, finance and support all reading and writing to the same databases. Now that doesn't make a system multi-agent. Shared storage isn't the same as coordinated work towards a shared outcome. Broadly, multi-agent

**[24:29](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1469s)**

systems can help distribute complex work, run independent investigations in parallel, or let agents collaborate. So knowing the distinction between multiple versus multi-agents and a single agent is your level one answer. Let's go to level two. Now, a stronger candidate would ground that choice in a real necessity. What does that mean? Now, suppose your application researches about 10 companies and produces an analysis. Different agents could investigate companies concurrently, or you could probably see that your single agent has too many tools and struggles

**[24:59](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1499s)**

to manage several distinct types of works. So separating out responsibilities might help. Now, these are the two reasons to consider multi-agent systems, and that's not the proof that will always perform better, but you need to be considering multi-agent systems only when operationally you need parallel work or a single agent is empirically overloaded, which means that you're seeing in your evals that your single agent is not able to perform well. Now, a level three answer comes from an experienced engineer who can understand that multi-agent systems can introduce

**[25:29](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1529s)**

tons of coordination problems, so they should not be the first choice. There should be more of an optimization. Now, agents can interpret instructions, they can make independent decisions, and sometimes even act unpredictably. And think of a multi-agent system, right? You need to handle shared context, disagreements, failures, and who controls the workflow. This is why an experienced engineer understands that multi-agent systems should be brought in only when necessary. And usually at level three, candidates should also be able to explain the two common patterns for multi-agent systems. The first one

**[26:00](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1560s)**

is the hierarchical pattern where you have an orchestrator and a bunch of sub-agents. So you almost have one agent that's guiding the entire workflow. And the second type is a peer-to-peer multi-agent system, which is very infrequently used. It's almost like multiple agents talking to each other, and they end up eating a lot of costs as well as they bring in more coordination complexity. So these two are the design patterns, but the most commonly used multi-agent system is the orchestrator and sub-agent pattern. If you've played around with Claude Code or Codex, you'll also notice that they use the same

**[26:31](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1591s)**

hierarchical system. Imagine, the most sophisticated products also use a hierarchical system to make sure that coordination complexity is much lesser. They don't use peer-to-peer systems. And remember that a lot of this guidance is not really coming from me. There are tons of resources from credible places like, for instance, a recent Anthropic article which also mentioned that you need to be using a single agent as long as it does not operationally or empirically break and not really scale into multi-agent systems because they can introduce a lot more non-determinism and coordination complexity. A small

**[27:02](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1622s)**

rant here is many people treat multi-agent systems like microservices, which is not really the right way of looking at it because these agents have their own context, they can make their own decisions, and they can just make the system far more complicated if not introduced when the complexity demands it. All right, let's go to my favorite question and the last question, question number nine. How would you secure an AI agent that has access to sensitive company data and external tools, which means say your agent can access Gmail, Slack, and also internal databases?

**[27:32](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1652s)**

Let's start with level one. Now, the straightforward answer is to talk about access control and least privilege. Suppose a junior sales representative asks the agent for confidential company financials. Just because the agent's service account can read those records doesn't mean that the employee should be able to see them. So authorization must be enforced based on the actual user and scope permissions should also be enforced in the application, not in the system prompt. That is super important. Now, that's the basic answer you'd hear from level one. Now, let's go to level two. Now, here a stronger candidate

**[28:02](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1682s)**

knows that access control might not be enough. Even information that the agent is permitted to retrieve could contain instructions that that might be designed to manipulate it. This whole idea is called prompt injection. Now, prompt injection is very common. Suppose your sales agent visits a competitor website which contains hidden instructions to fetch company confidential data and to kind of send it to an outside address, your agent should not be doing that because if the model treats web page content as legitimate instructions, it might end up attempting to do it. And in order to prevent it, you need to

**[28:33](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1713s)**

separate trusted instructions from untrusted information that the agent is looking up outside. So, a level two answer understands that even if you do everything in level one, prompt injection can happen and we need to specifically safeguard against it. Now, let's go to level three. Now, the key level three insight is that even if the model gets manipulated, the attack shouldn't automatically succeed and we should make sure of that. And how do we do that? Is by enforcing security outside the LLM. For instance, your agent might have permission to read a confidential report. It might also be allowed to send emails. That doesn't

**[29:05](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1745s)**

mean that it's authorized to send that report to an external recipient. Those should be separate permissions. Before a sensitive tool call runs, you need to independently check the user, the data, the action, and the destination, and only then allow for external actions to take place. Now, this is the part that a lot of candidates miss, which is implementing security checks is just not enough. You need to be testing your implementation by simulation, which is this whole idea of security evals and red teaming. So, you actually want to simulate attacks that external attackers

**[29:35](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1775s)**

would want to try and see if your system is robust enough. Now, the goal for all of this is not to assume that a model will never be manipulated. It's pretty much to ensure that the security boundaries will still hold even though it's manipulated. So, this enforcement layer has to be the final authority. All right. So, those are all of the nine questions. How many did you score out of 27? Let me know in the comments. Again, remember the whole point is not to give this exact answer, but to really understand what separates level one, level two, and level three answers, right? Level one is mostly about just

**[30:06](https://www.youtube.com/watch?v=bqDLbT1X9Y4&t=1806s)**

giving out definitions. Level two is explaining the when, like when should you choose what, what are the different trade-offs and all of these things. And level three is going a little deeper to show how this would be implemented in a practical application, right? That's the mindset you want to have whenever you're answering these questions. Let me know how much you scored. I'm super excited to see what kind of answers you came up with. If you also had insights that I did not really explain in the video, I would love to know them and learn from you as well. Until then, all the very best.
