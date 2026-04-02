QA_PAIRS = [
    {
        "question": "What is generative AI and what types of content can it produce?",
        "ground_truth": "Generative AI is a class of AI algorithms capable of producing novel content in formats such as text, audio, video, pictures, and code based on user prompts."
    },
    {
        "question": "How long did it take ChatGPT to reach one million users?",
        "ground_truth": "ChatGPT reached one million users in about five days."
    },
    {
        "question": "What is the core functionality of a language model?",
        "ground_truth": "A language model predicts the next word or token given a context window of preceding words by outputting a probability distribution over all possible words in its vocabulary."
    },
    {
        "question": "Why are completions from language models not deterministic?",
        "ground_truth": "Because each word is sampled from a probability distribution at each step, introducing randomness that allows different completions for the same prompt on every run."
    },
    {
        "question": "What is prompt engineering?",
        "ground_truth": "Prompt engineering is the practice of crafting initial text to elicit useful outputs from a GenAI model, such as encouraging the model to decompose a problem into subproblems to improve logical reasoning."
    },
    {
        "question": "What was the key innovation of the transformer architecture introduced in 2017?",
        "ground_truth": "Transformers capture long-range relationships between tokens by processing the entire context window at once non-sequentially, making gradient-based optimization more effective than RNNs."
    },
    {
        "question": "What is in-context learning in GPT-3?",
        "ground_truth": "In-context learning is specifying a few labeled examples directly in the prompt to repurpose a pre-trained language model for a specific task, without requiring expensive weight adjustments or fine-tuning."
    },
    {
        "question": "What is Word2Vec and who introduced it?",
        "ground_truth": "Word2Vec is a neural network introduced by Mikolov et al in 2013, trained to predict words from neighboring context, producing vector representations that reflect semantic relationships between words."
    },
    {
        "question": "What is the difference between pre-training and supervised fine-tuning?",
        "ground_truth": "Pre-training learns task-agnostic features from large unlabelled datasets, while supervised fine-tuning uses those learned representations to train on a specific downstream task with labeled data."
    },
    {
        "question": "How large is GPT-3 in terms of parameters and training data?",
        "ground_truth": "GPT-3 is a 175 billion parameter model trained on 570 GB of text data."
    },
    {
        "question": "What is contrastive learning?",
        "ground_truth": "Contrastive learning creates auxiliary labeling tasks from unlabelled data to learn semantically relevant representations, such as training a model to recognize random crops from the same image as positive matches."
    },
    {
        "question": "What are foundation models?",
        "ground_truth": "Foundation models are large models pre-trained on broad corpora of related tasks or unlabelled datasets to amortize the cost of limited-data downstream tasks, extending the LLM paradigm to other domains."
    },
    {
        "question": "What is InstructGPT and how does it differ from GPT-3?",
        "ground_truth": "InstructGPT is fine-tuned after pre-training to follow user instructions using labeled demonstrations and human feedback via reinforcement learning, whereas GPT-3 is only trained for text completion."
    },
    {
        "question": "What role did deep learning play in representation learning?",
        "ground_truth": "Deep learning automated the process of representation learning using multi-layer neural networks that progressively convert data into more manageable forms, replacing hand-crafted domain-specific representations."
    },
    {
        "question": "What contributed to hallucination in language models?",
        "ground_truth": "The randomness introduced by sampling the next word from a probability distribution at each step partly contributes to hallucination in language models."
    },
    {
        "question": "What are the main components of a deep neural network?",
        "ground_truth": "A deep neural network consists of input layers, hidden layers with neurons and activation functions, and output layers. The layers are connected by weighted connections that are learned during training through backpropagation."
    },
    {
        "question": "How does backpropagation work in neural networks?",
        "ground_truth": "Backpropagation is an algorithm that computes the gradient of the loss function with respect to each weight in the network by applying the chain rule backwards through the network layers, allowing efficient updates of weights during training."
    },
    {
        "question": "What are activation functions and why are they important?",
        "ground_truth": "Activation functions introduce non-linearity to neural networks, allowing them to learn complex patterns. Common activation functions include ReLU, sigmoid, and tanh, enabling the network to approximate non-linear mappings between inputs and outputs."
    },
    {
        "question": "What is the vanishing gradient problem?",
        "ground_truth": "The vanishing gradient problem occurs when gradients become exponentially small during backpropagation in deep networks, preventing lower layers from learning effectively. This is addressed using techniques like batch normalization and residual connections."
    },
    {
        "question": "What are recurrent neural networks (RNNs) used for?",
        "ground_truth": "RNNs are designed to process sequential data by maintaining hidden states that carry information from previous time steps. They are used for tasks like language modeling, machine translation, and time series prediction where order and context matter."
    },
    {
        "question": "How do convolutional neural networks (CNNs) work?",
        "ground_truth": "CNNs use convolutional layers with learned filters to detect local patterns in data, pooling layers to downsample features, and fully connected layers for classification. This architecture is particularly effective for image processing and computer vision tasks."
    },
    {
        "question": "What is the attention mechanism in neural networks?",
        "ground_truth": "The attention mechanism allows models to focus on relevant parts of the input by computing weighted combinations of input elements. It enables the model to learn which parts of the input are most important for a given task."
    },
    {
        "question": "What are the key differences between CNNs and RNNs?",
        "ground_truth": "CNNs use convolutional filters to process spatial data with parameter sharing, making them efficient for images. RNNs maintain hidden states for sequential processing, making them better for temporal or sequential data like text and time series."
    },
    {
        "question": "How does transfer learning improve model performance?",
        "ground_truth": "Transfer learning reuses features learned from large datasets on one task to accelerate learning on a related task with limited data. This allows models to leverage pre-trained weights and requires less data and computation for fine-tuning."
    },
    {
        "question": "What role does critical thinking play in evaluating AI systems?",
        "ground_truth": "Critical thinking in AI evaluation involves questioning assumptions, scrutinizing evidence, considering alternative explanations, and assessing the reliability and limitations of models. It helps identify biases, failure modes, and potential harms in AI systems."
    },
    {
        "question": "How can bias in AI systems be detected and mitigated?",
        "ground_truth": "Bias detection involves analyzing model performance across demographic groups and identifying disparities. Mitigation strategies include using diverse training data, applying fairness constraints during training, and implementing bias correction techniques."
    },
    {
        "question": "What is explainability in machine learning?",
        "ground_truth": "Explainability refers to the ability to understand and interpret how a machine learning model makes its predictions. Techniques include feature importance analysis, SHAP values, LIME, attention visualization, and rule extraction."
    },
    {
        "question": "What ethical considerations should guide AI development?",
        "ground_truth": "Key ethical considerations include transparency about model capabilities and limitations, fairness and non-discrimination, privacy protection, accountability for outcomes, and alignment with human values and social good."
    },
]
