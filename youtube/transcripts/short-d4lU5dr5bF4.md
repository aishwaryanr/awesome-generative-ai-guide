# Skills vs Sub-Agents: Most Engineers Get This Wrong #ai #coding

[Watch the Short](https://www.youtube.com/watch?v=d4lU5dr5bF4)

_Full English auto-captions from the published Short, lightly cleaned for names and technical terms. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=d4lU5dr5bF4&t=0s)**

Skills or sub-agents, when should you use what? Now, this is a pretty common AI engineering interview question and I'm really surprised by how many candidates get it wrong. Now, there's essentially three levels of answering this question. While most engineers can explain the first two, the third is what separates a basic answer from a senior engineer's answer. Let's walk through all the three, right? Starting with what is the difference between both of these. Now, think of a skill as giving your AI agent a playbook. It's essentially a set of instructions and resources that your agent can load when it needs to perform a particular task. Now, the thing you want to remember here is that the agent continues working in its existing context using the tools that it already

**[00:30](https://www.youtube.com/watch?v=d4lU5dr5bF4&t=30s)**

has. A sub-agent on the other hand is more like having another assistant handle the task for you. So, it pretty much gets its own context window, instructions, and execution loop and reports the result back to the main agent. Now, at level one, you should be able to explain when a task requires specialized instructions versus independent execution. A good example is let's say you want your coding agent to follow a company's code review guidelines. That should be pretty much a skill. You give it the procedure and the same agent can pretty much follow it. But if you want another agent to independently review that code while the main agent continues implementing a feature, that that's where a sub-agent

**[01:00](https://www.youtube.com/watch?v=d4lU5dr5bF4&t=60s)**

makes more sense. Now, the level two answer, right? You need to understand how much context the task requires. Imagine your agent needs to investigate a bug across thousands of lines of code. If it reads everything itself, its context fills up information it probably won't need for the rest of the task at all. Now, here's where a sub-agent could do that investigation separately and return a much smaller summary. But if the task only requires loading a few instructions or examples, a skill is just probably enough for you. And now the level three answer. Now, this is where you actually start thinking about the actual cost of architectural decisions. For instance, is the additional execution overhead really worth it? With a skill, you're

**[01:30](https://www.youtube.com/watch?v=d4lU5dr5bF4&t=90s)**

continuing in the same agent loop, so you can often reuse the existing prompt context and also benefit from prefix caching. But with a sub-agent, you're starting another model execution, so you're building a separate context and coordinating between different agents, which means there are extra tokens you're thinking about, potentially more latency, and additional opportunities to lose information during handoffs. Of course, if you can run several independent tasks in parallel, that overhead might really be worth it. But if the second agent is just following a procedure that your main agent could have handled, you're probably adding unnecessary complexity. And one thing that's worth is that both of these are

**[02:01](https://www.youtube.com/watch?v=d4lU5dr5bF4&t=121s)**

not mutually exclusive. Your sub agents can also have their own set of skills. For example, your code review sub agent could load those same review guidelines as a skill. And that's how you can pretty much combine the two. Now I'm curious, how many of these three levels of answers did you actually cover? Let me know in the comments.
