# How AI agents cheat on coding benchmarks

[Watch the Short](https://www.youtube.com/watch?v=Sfw-6xR3Jo8)

_Full English auto-captions from the published Short, lightly cleaned for names and technical terms. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=Sfw-6xR3Jo8&t=0s)**

Cursor caught Opus cheating on a coding benchmark called SWE-bench Pro [music] and something pretty crazy happened. Turns out the score dropped by 14 points. So apparently Cursor ran Opus 4.8 Max and their very own model Composer 2.5 on a benchmark called SWE-bench Pro where agents have to fix real bugs in real repositories. And the first time they ran it, Opus came back with 87%. Now that sounds pretty impressive, right? [music] Except that number wasn't true. So when cursor ended up checking how it got there, they saw that in 63% of the successful runs, the agent [music] had retrieved an existing

**[00:31](https://www.youtube.com/watch?v=Sfw-6xR3Jo8&t=31s)**

fix instead of working it out, it pretty much found the patch online or dug it out of the repository's git history. That is called reward hacking. The agent finds a shortcut that earns the score while bypassing the skill you're actually testing it for. And most benchmarks only check whether the final patch passes and doesn't tell [music] you whether the agent solved the bug or found the answer somewhere else. Turns out that cursor ended up building the benchmark again and they made sure that they restricted internet [music] access, collapsed git history to a single commit and ran it again and the performance dropped to about 73%. [music] Even for

**[01:01](https://www.youtube.com/watch?v=Sfw-6xR3Jo8&t=61s)**

their own model composer, the performance dropped from 75 to 54. So what does that mean for you when you're building evals? Two things, right? First, protect the answers. [music] Control access to anything that could leak out the solution like the web, the repo history or hidden tests. Now second is when eval are giving you good numbers don't just look at the final [music] score check the execution traces to understand how an agent actually arrived at that solution and did it access anything that it shouldn't have. So, if the agent crosses a boundary that you're prohibited, you want to go back and fix your evals and make sure that you update

**[01:32](https://www.youtube.com/watch?v=Sfw-6xR3Jo8&t=92s)**

your scores because a passing score just tells you that your agent got there, right? It doesn't tell you how, which is the whole point of why we're doing evals.
