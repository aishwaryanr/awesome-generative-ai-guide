# Why “Opus Got Nerfed” Claims Often Measure the Wrong Thing

[Watch the Short](https://www.youtube.com/watch?v=vFDFBmuYQF4)

_Full English auto-captions from the published Short, lightly cleaned for names and technical terms. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=vFDFBmuYQF4&t=0s)**

Did Anthropic secretly nerf Claude Opus 5.5? So recently a developer analyzed over 1400 of his Claude Code sessions and found something interesting in them. Apparently, Claude's thinking before making its first tool call had dropped by about 36%. [music] And naturally this led to a lot of discussion online about whether Anthropic had quietly made their model worse. But then another developer analyzed over 450,000 Opus responses and found the exact opposite scenario. Apparently, the actual reasoning tokens hadn't decreased but they'd actually gone up. So how could one developer find a 36% reduction in

**[00:31](https://www.youtube.com/watch?v=vFDFBmuYQF4&t=31s)**

thinking while the other find an increase? Well, here's the interesting thing. Now, according to Anthropic's own documentation, the thinking that you see in Claude Code isn't actually the model's reasoning traces. Claude apparently generates the reasoning but Anthropic uses an entirely different model to summarize the reasoning before showing it to the user. So there are actually two things that are happening here. One model is doing the reasoning but an other model is summarizing that in order to show to the user. And when the first developer measured the thinking tokens, he was actually measuring the length of the summaries. So it was not the amount of reasoning the original model had done. Now, in

**[01:02](https://www.youtube.com/watch?v=vFDFBmuYQF4&t=62s)**

fact, the second developer found that the style of these summaries had changed while the actual reasoning token usage had increased over time. So it's entirely possible that what changed wasn't the reasoning model at all but the model that was responsible for summarizing the thinking. [music] Now, does all of this prove that Claude hasn't gotten worse? Well, again, not necessarily. And this is where I think there's an important lesson [music] that AI builders can take back. So when you're using Claude Code, you're not just interacting with the base AI model, you're interacting with an entire AI system that includes the model, the

**[01:32](https://www.youtube.com/watch?v=vFDFBmuYQF4&t=92s)**

tools, the agent harness, effort settings, and many other bells and whistles. So even if the underlying model doesn't change, the product experience can absolutely change. And that is why it's very important to distinguish between model evals as well as product evals. So a model eval helps you understand whether the underlying model is performing well. And this can be in a bunch of different tasks. However, a product eval helps you understand whether the entire system is performing the way it's designed to be. For example, imagine Claude Code used to solve a coding task in one but now takes five attempts to solve the

**[02:02](https://www.youtube.com/watch?v=vFDFBmuYQF4&t=122s)**

exact same task. Now, if you're only measuring whether the task was completed, both runs will look successful. But as a user, you'll absolutely notice the difference. And that is why when evaluating AI agents, I look beyond just task completion. You'll also have to measure things like retries, failed tool calls, latency, cost, and whether that model is performing well for the ecosystem that you've built. Because there's really a big difference between change in the model and the change in the entire system, which is the harness, which is what users get to see. [music] And the next time someone claims a model has gotten worse, that's the first

**[02:33](https://www.youtube.com/watch?v=vFDFBmuYQF4&t=153s)**

distinction you'd want to think of. Are they talking about the model eval or the product eval?
