# Google's AI agent rewrote its own harness: 5% to 40%

[Watch the Short](https://www.youtube.com/watch?v=5cqh54tKw6Y)

_Full English auto-captions from the published Short, lightly cleaned for names and technical terms. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=5cqh54tKw6Y&t=0s)**

Google seems to be silently cooking something in the AI self-improvement space and I think this would be a really big deal. Like this is the third paper I've come across from Google on self-improving agents and I'm seriously starting to think they're on to something. Now think about how you use Claude Code or Codex today, right? You probably have a bunch of skills, rules, and instructions telling how you want things to get done. For instance, some of us probably prefer visual explanations over long paragraphs or you're someone who prefers nuanced writing over say extreme claims. And all those personalizations that we do to make sure that your Claude Code or Codex

**[00:31](https://www.youtube.com/watch?v=5cqh54tKw6Y&t=31s)**

is actually very personalized to you. Now imagine a world where your agent could learn from these patterns and improve its own code without you having to configure it, right? It's almost like Claude writes code for itself and develops new versions for you. It's kind of the whole promise behind self-improving agents [music] and Google's latest paper explores a really interesting piece of that problem. So essentially the researchers start with [music] a basic coding agent powered by Frozen Gemini model and then tried five different ways of improving it. Apparently first they gave the agent multiple attempts at the same problem

**[01:02](https://www.youtube.com/watch?v=5cqh54tKw6Y&t=62s)**

and that did not improve performance. [music] And then they tried adding more instructions based on previous mistakes and turns out the performance actually got [music] worse. But then they did something different. Instead of changing the model or its instructions, [music] they allowed another AI model to modify the actual Python code running the agent. [music] For example, the optimizer discovered that the agent was repeatedly reading enormous files and exhausting its context. [music] So it went ahead and modified the context manager to compress old outputs. It also changed the file viewing tools to return smaller, more relevant sections. [music]

**[01:32](https://www.youtube.com/watch?v=5cqh54tKw6Y&t=92s)**

And when it noticed the agent was declaring tasks complete without properly testing its code, it added verification checks that [music] could actually block the agent from finishing. So think of it, right? These weren't just new instructions, [music] they were changes to how the agent inherently operated. So it was going and changing the code. [music] And the results also seemed pretty impressive. The original agent was able to solve just 5% of the coding problems and after all these targeted improvements, it [music] solved 40%. It's like an eightfold improvement without doing anything with the at all. And when they transfer the improved

**[02:02](https://www.youtube.com/watch?v=5cqh54tKw6Y&t=122s)**

harness to a stronger Gemini model, many of those improvements continue to work. Now, this is a very small experiment and we haven't really solved continuous self-improvement for agents yet, but I really think the space will pick up a lot of steam next year and I'm continuously reading a bunch of self-improvement papers from Google, so you never know they're already thinking of that much before their competitors probably get at it. Now think [music] of what this means for consumers, right? If we eventually moved self-improvement from just fixing coding agent failures to maybe learning how individual users prefer to work, then there's no need of

**[02:32](https://www.youtube.com/watch?v=5cqh54tKw6Y&t=152s)**

manually maintaining dozens of skills, instructions, etc. Our agents could identify useful patterns, improve their own workflows, and validate whether those changes [music] help. So your Claude Code could eventually be very different from mine and each of us might have our personalized versions and essentially personalized products that are writing code for themselves. [music] And eventually the next big improvement in AI agents is not even the models at all, but the software or the harness around these [music] models that essentially are improving themselves.
