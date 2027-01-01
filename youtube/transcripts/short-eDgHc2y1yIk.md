# Can a Laptop Really Run a 744 Billion Parameter Model?

[Watch the Short](https://www.youtube.com/watch?v=eDgHc2y1yIk)

_Full English auto-captions from the published Short, lightly cleaned for names and technical terms. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=eDgHc2y1yIk&t=0s)**

Someone apparently ran a 744 billion parameter model without an expensive GPU. This actually started with an independent developer who wanted to see if he could run one of the largest open source AI models on his laptop. Turns out he had just about 25 GB of RAM, no expensive GPU, and decided to experiment anyway. The model is called GLM 5.2 if you've not heard of it, and normally something this large would need hundreds of gigabytes of memory. But GLM 5.2 is kind of different in the sense that it uses a special architecture called Mixture of Experts. And essentially, instead of using the entire neural network to generate each token, it has

**[00:30](https://www.youtube.com/watch?v=eDgHc2y1yIk&t=30s)**

multiple smaller neural networks, which are essentially called experts, and a router that can decide which ones should be activated. So even though the model has 744 billion parameters, only about 40 billion parameters are required for each token, and they are the ones that get active. And this developer realized that he could take advantage of this fact. Now he kept the parts of the model that were always needed in RAM and stored the remaining experts on his laptop's SSD. And whenever the router selected an expert, the system would load it from the SSD if it wasn't already on the memory, similar to how caches work for instance. And turns out he was able to get it working, but it

**[01:01](https://www.youtube.com/watch?v=eDgHc2y1yIk&t=61s)**

was incredibly slow. I mean, for the obvious reason that you're loading something from memory every time while generating a token. And turns out that generating each token was taking about 10 to 20 seconds because reading these model weights from the SSD is much slower than accessing them from RAM obviously. But now turns out there was another developer who managed to run the same model at around two tokens per second on a MacBook Pro with about 64 GB of memory. So what he did is use caching to keep frequently selected experts in RAM, reducing the amount of data that had to be loaded from SSD. And of course, he was using a much more

**[01:31](https://www.youtube.com/watch?v=eDgHc2y1yIk&t=91s)**

powerful laptop, so the speeds aren't directly comparable. We've gotten to the point where developers can run models with hundreds of billions of parameters on their personal [music] computers by being clever about how they use memory. And kind of curious how much faster local inference will get just over the next few years. Would you actually run a model this big at two tokens per second or would you rather run a smaller one much faster?
