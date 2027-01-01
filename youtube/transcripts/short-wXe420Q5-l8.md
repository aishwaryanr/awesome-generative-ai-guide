# AI Agents Write Code Faster Than Git Can Merge #ai #coding #tech

[Watch the Short](https://www.youtube.com/watch?v=wXe420Q5-l8)

_Full English auto-captions from the published Short, lightly cleaned for names and technical terms. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=wXe420Q5-l8&t=0s)**

AI agents are producing code so fast that even Git is becoming a bottleneck and Anthropic just had to build an entirely new system to handle this. So, apparently in May this year, Anthropic was merging about 2,500 code changes [music] per day and by September it was about 30,000. That's about 12 times increase [music] in just four months. Now, if you've worked with Git, you'll know that to work on a repository you typically clone it or check out the files that you need. That works perfectly fine when a team of developers is working on the code. But now imagine thousands of AI agents constantly spinning up, making changes, running

**[00:30](https://www.youtube.com/watch?v=wXe420Q5-l8&t=30s)**

tests and starting over. Anthropic was doing around 25 million checkouts a day. If every one of those downloaded the full repository, it should have meant over 600 petabytes of data transfer every day. That's an absurd amount of data rate. Apparently they tried shallow clones, fast checkouts and even running hundreds of Git mirrors. None of it could keep up. So Anthropic spent five months building its own source control system called Scion. Instead of every AI agent downloading an entire repository, agents access just the files and the history they actually need and check out started taking seconds instead of minutes and apparently Scion uses 200

**[01:02](https://www.youtube.com/watch?v=wXe420Q5-l8&t=62s)**

times lesser CPU and memory than their old Git setup. This whole thing is super funny because AI agents created the scaling problem in the first place and turns out Claude wrote most of the code for the system that solved it, which is Scion and just seven engineers built this. Anthropic says Scion isn't a general replacement for Git and most teams won't need one, but I really think there's a bigger lesson here. For decades our software engineering tools have been designed around humans writing and managing code and now that AI agents are operating at a completely different scale, the bottleneck is shifting from writing code to everything that happens

**[01:32](https://www.youtube.com/watch?v=wXe420Q5-l8&t=92s)**

around it. Think testing, reviewing, integrating changes and managing the infrastructure that supports all of this. And I really think we're going to see a lot more engineering systems being redesigned simply because they were never built for this volume of work.
