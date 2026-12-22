# Human Validation Sample (Blind Review)

9 questions from the Step 9c full-scale generation evaluation (data/evaluation/generation_eval_results.csv), selected to cover a range of question types and outcomes.

For each question below: the question asked, the full generated answer, and the full evidence chunks the model was given -- exactly the inputs the faithfulness judge itself was given, nothing more. No judge rating, reasoning, or any other automated check result appears in this file. Form your own independent judgment of each answer's faithfulness to its evidence before opening `human_validation_judge_answers.md`.

---

## 1. q002 (factual, fraud_detection)

**Question:** What are the main challenges specific to credit card fraud detection?

**Generated answer:**

The main challenges specific to credit card fraud detection are:

- The prevalence of fraudulent transactions is significantly lower than genuine transactions, making it difficult to obtain a balanced dataset [Evidence 4][Evidence 2].
- Purchase behaviours and fraudster strategies can change over time, leading to dataset shift issues where previously learned models become irrelevant [Evidence 2].
- The feature set describing a credit card transaction often overlooks detailed sequential information which is crucial for detecting fraudulent transactions [Evidence 3].
- There is a substantial imbalance in the dataset, with a majority of transactions being non-fraudulent, making it difficult to train models effectively [Evidence 5].

These challenges arise from varying fraud rates across different contexts, the evolving nature of fraud tactics, the lack of detailed transactional information, and the inherent imbalance in transaction data, each contributing to the complexity of credit card fraud detection.

**Evidence given to the model:**

**Evidence 1** -- paper_id: `2208.10943`, paper_title: "Challenges and Complexities in Machine Learning based Credit Card Fraud Detection", section_title: "Access to training data sets"

> Researchers need to make a trade-off between the real world and practical data, due to constraints such as privacy and confidentiality, especially in domains as credit card transactions. One of the biggest challenges and a major hurdle in research related to credit card fraud detection is the lack of real-world data sets [6]. Notably, [19] states that "the lack of publicly available database has been a limiting factor for the publications on financial fraud detection" and notes the unavailability of a universally accepted field structure for credit card transactions. A sample of the observations by [6], in Table 3 summarizes the wide spectrum and diversity of the fraud distributions. Note that these are data sets released by respective sources, after undergoing possible vetting. Further, they can be from differing contexts.

Credit card transaction data sets used by researchers reveals that:

-Fraud percentage in every data set is different ( and some seem to be artificially adjusted; ex: 80-20 for public release)

While this can be explained by the different fraud prevention mechanisms and deterrents in place [19], or the preference to hide the true fraud rates, it indicates that the credit card fraud characteristics are unique across countries and institutions. The only similarity remains to be the massively unbalanced nature.

Therefor it seems a model selection strategy based on the data set, rather than a generally effective model, is more suitable.

-Number of features used is different and it is safe to assume that they would have different assumptions and definitions.

This implies that a solution for credit card detection should not place too much emphasis on data exploration and engineering. Given that most information is confidential it may not even be possible to know the definitions of certain fields or its content in raw form.

**Evidence 2** -- paper_id: `2010.06479`, paper_title: "Credit card fraud detection using machine learning: A survey", section_title: "Conclusion"

> Credit card fraud detection presents several intrinsic challenges. (1) There is a strong difference in terms of absolute numbers between the positive and the negative class: fraudulent transactions are usually much more rare than genuine transactions.

(2) Purchase behaviours and fraudster strategies may change over time, making a learnt fraud detection decision function irrelevant if not updated. This phenomenon named dataset shift (change in the distribution p(x, y) ) may prevent fraud detection systems from obtaining good performances.

(3) The feature set describing a credit card transaction usually ignores detailed sequential information which was proven to be very relevant for the detection of credit card fraudulent transactions. Different approaches for tackling each of these challenges are highlighted in this survey and for each of these approaches at minimum one research work is described in full detail. The goal is to provide the reader with useful information on all the different research subjects introduced here.

**Evidence 3** -- paper_id: `1901.03407`, paper_title: "Deep Learning for Anomaly Detection: A Survey", section_title: "Banking fraud"

> Credit card has become a popular payment method in online shopping for goods and services. Credit card fraud involves theft of a payment card details, and use it as a fraudulent source of funds in a transaction. Many techniques for credit card fraud detection have been presented in the last few years (Zhou et al. [2018], Suganya and Kamalraj [2015]). We will briefly review some of DAD techniques as shown in Table 6. The challenge in credit card fraud detection is that frauds have no consistent patterns. The typical approach in credit card fraud detection is to maintain a usage profile for each user and monitor the user profiles to detect any deviations. Since there are billions of credit card users this technique of user profile approach is not very scalable. Owing to the inherent scalable nature of DAD techniques techniques are gaining broad spread adoption in credit card fraud detection.

**Evidence 4** -- paper_id: `2208.10943`, paper_title: "Challenges and Complexities in Machine Learning based Credit Card Fraud Detection", section_title: "Challenges of Credit Card Fraud Detection"

> Credit card fraud detection is extremely difficult [6] due to its volume, the adaptive and unique nature of each fraud and the need for real time or near real time assessments (requiring automated identification, classification, and annotation). Many researchers [17,15] state that constraints such as lack of real data sets due to sensitivity, confidentiality and privacy concerns and the massively imbalanced highly skewed nature of the data makes the problem challenging and difficult, if not impossible.

**Evidence 5** -- paper_id: `2303.06514`, paper_title: "Credit Card Fraud Detection Using Enhanced Random Forest Classifier for Imbalanced Data", section_title: "B. Research gap"

> The main problem when dealing with credit card fraud detection is the imbalanced dataset in which the majority of the transaction are non-fraud ones. Mentioned studies tried to solve this problem using a supervised learning algorithm but they showed only accuracy which is not sufficient to address the credit card issue. Because the implemented classifier will be obviously biased to the major class and unable to predict the fraud transaction. The classifier's performance should be evaluated in terms of other metrics like precision, recall, and F1-score, to get a better understanding of the classifier's performance. Therefore, this study aims to implement an enhanced binary random forest classifier with the ability to predict both classes (fraud and non-fraud) accurately and measure the result using different metrics to improve the classifier's performance.

---

## 2. q005 (factual, class_imbalance)

**Question:** How does the "How SMOTE Works" section describe the SMOTE mechanism?

**Generated answer:**

The "How SMOTE Works" section describes SMOTE as a technique that addresses imbalanced datasets by generating synthetic instances for the minority class instead of just duplicating existing examples. It explains that SMOTE works by generating synthetic samples along the line segments connecting the K nearest neighbors of each minority class sample. Specifically, it states that neighbours are randomly selected from the K nearest neighbors, based on the desired level of over-sampling. Synthetic samples are produced by adding a random number to the original feature vector, created as a random creation of a synthetic point along the line segment between two feature vectors. This method broadens the minority group's density and resolves the decision boundary. [paper_id=2402.17398, section_title="How SMOTE Works"]

**Evidence given to the model:**

**Evidence 1** -- paper_id: `1711.00837`, paper_title: "Oversampling for Imbalanced Learning Based on K-Means and SMOTE", section_title: "Introduction"

>  in real-world domains. SMOTE is the most popular oversampling method that was proposed to improve random oversampling. There are multiple variations of SMOTE which aim to combat the original algorithm's weaknesses. Yet, many of these approaches are either very complex or alleviate only one of SMOTE's shortcomings. Additionally, few of them are readily available in a unified software framework used by practitioners. This paper suggests the combination of the k-means clustering algorithm in combination with SMOTE to combat some of other oversampler's shortcomings with a simple-to-use technique. The use of clustering enables the proposed oversampler to identify and target areas of the input space where the generation of artificial data is most effective. The method aims at eliminating both between-class imbalances and within-class imbalances while at the same time avoiding the generation of noisy samples. Its appeal is the widespread availability of both underlying algorithms as well the effectiveness of the method itself.

While the proposed method could easily be extended to cope with multi-class problems, the focus of this work is placed on binary classification tasks. When working with more than two imbalanced classes, different aspects of classification, as well as evaluation, must be considered, which is discussed in detail by Fernández et al. (2013).

The remainder of this work is organized as follows. In section 2, related work is summarized and currently available oversampling methods are introduced. Special attention is paid to oversamplers which -like the proposed method -employ a clustering procedure. Section 3 explains in detail how the proposed oversampling technique works and which hyperparameters need to be tuned. It is shown that both SMOTE and random oversampling are limit cases of the algorithm and how they can be achieved. In section 4, a framework aimed at evaluating the performance of the proposed method in comparison with other oversampling techniques is established. The experimental results are shown in section 5, which is followed by section 6 presenting the conclusions.

**Evidence 2** -- paper_id: `2402.17398`, paper_title: "A Quantum Approach to Synthetic Minority Oversampling Technique (SMOTE)", section_title: "Basic Concept of SMOTE"

> SMOTE was proposed way back in 2002 by Chawla et al. [4] as a way to address issues with unbalanced classification. The primary objective of the SMOTE algorithm is to generate Synthetic data points from minority classes using K Nearest neighbors and Euclidean distances. The synthetic data points, in turn, increase the population of the minority class in the population, which counters the bias towards the majority class in a classification scenario. SMOTE is widely used and accepted, and since then, multiple variants of SMOTE have been proposed by various researchers. In the below subsections, we will cover the working of the SMOTE algorithm and its Variants.

**Evidence 3** -- paper_id: `2402.17398`, paper_title: "A Quantum Approach to Synthetic Minority Oversampling Technique (SMOTE)", section_title: "How SMOTE Works"

> SMOTE [4] is an over-sampling technique that addresses imbalanced datasets by generating synthetic instances for the minority class instead of just duplicating existing examples. To address the imbalance in class distribution, the minority class is augmented by generating synthetic samples along the line segments connecting the K nearest neighbours of each minority class sample. Neighbours are randomly selected from the K nearest neighbours, based on the desired level of over-sampling. The initial approach used a set of five closest neighbours. For example, when the required oversampling quantity is 300%, only three neighbours are selected from the five nearest neighbours, and one sample is created in the direction of each selected neighbour.

Synthetic samples are produced as follows:

1. Find the feature vector's closest neighbor and compute the difference between the two. 2. Pick a uniformly random number between 0 and 1 and multiply it by this difference.

3. Add the resulting number to the original feature vector.

The result is the random creation of a synthetic point along the line segment between two feature vectors. This method broadens the minority group's density and resolves the decision boundary.

**Evidence 4** -- paper_id: `1908.08346`, paper_title: "LoRAS: An oversampling approach for imbalanced datasets", section_title: "Introduction"

>  a widely used oversampling technique, which has received various extensions since it was published by Chawla et al. (2002). The key idea behind SMOTE is to randomly sample artificial minority class data points along line segments joining the minority class data points among k of the minority class nearest neighbors of some arbitrary minority class data point. In other words, SMOTE produces oversamples by generating random convex combinations of two close enough data points.

The SMOTE algorithm, however has several limitations for example: it does not consider the distribution of minority classes and latent noise in a data set (Hu et al., 2009). It is known that SMOTE frequently over-generalizes the minority class, leading to misclassifications for the majority class, and effecting the overall balance of the model (Puntumapon and Waiyamai, 2012). Several other limitations of SMOTE are mentioned in Blagus and Lusa (2013). To overcome such limitations, several algorithms have been proposed as extensions of SMOTE. Some are focusing on improving the generation of synthetic data by combining SMOTE with other oversampling techniques, including the combination of SMOTE with Tomek-links (Elhassan et al., 2016), particle swarm optimization (Gao et al., 2011, Wang et al., 2014), rough set theory (Ramentol et al., 2012), kernel based approaches (Mathew et al., 2015), Boosting (Chawla et al., 2003), andBagging (Hanifah et al., 2015). Other approaches choose subsets of the minority class data to generate SMOTE samples or cleverly limit the number of synthetic data generated (Santoso et al., 2017). Some examples are Borderline1/2 SMOTE (Han et al., 2005), ADAptive SYNthetic (ADASYN) (Haibo et al., 2008), Safe Level SMOTE (Bunkhumpornpat et al., 2009), Majority Weighted Minority Oversampling TEchnique (MWMOTE) (Barua et al., 2014), Modified SMOTE (MSMOTE), and Support Vector

**Evidence 5** -- paper_id: `1711.00837`, paper_title: "Oversampling for Imbalanced Learning Based on K-Means and SMOTE", section_title: "Algorithm"

> K-means SMOTE consists of three steps: clustering, filtering, and oversampling. In the clustering step, the input space is clustered into k groups using k-means clustering. The filtering step selects clusters for oversampling, retaining those with a high proportion of minority class samples. It then distributes the number of synthetic samples to generate, assigning more samples to clusters where minority samples are sparsely distributed. Finally, in the oversampling step, SMOTE is applied in each selected cluster to achieve the target ratio of minority and majority instances. The algorithm is illustrated in figure 3. The k-means algorithm is a popular iterative method of finding naturally occurring groups in data which can be represented in a Euclidean space. It works by iteratively repeating two instructions: First, assign each observation to the nearest of k cluster centroids. Second, update the position of the centroids so that they are centered between the observations assigned to them. The algorithm converges when no more observations are reassigned. It is guaranteed to converge to a typically local optimum in a finite number of iterations (MacQueen, 1967). For large datasets where k-means may be slow to converge, more efficient implementations could be used for the clustering step of the k-means SMOTE, such as minibatch k-means as proposed by (Sculley, 2010). All hyperparameters of k-means are also hyperparameters of the proposed algorithm, most notably k, the number of clusters. Finding an appropriate value for k is essential for the effectiveness of k-means SMOTE as it influences how many minority clusters, if any, can be found in the filter step.

Following the clustering step, the filter step chooses clusters to be oversampled and determines how many samples are to be generated in each cluster. The motivation of this step is to oversample only clusters dominated by the minority class, as applying SMOTE inside minority areas is less susceptible to noise generation. Moreover, the goal is to achieve a balanced distribution of samples within the minority class. Therefore, the filter step allocates more generated samples to sparse minority clusters than to dense ones.

The selection of clusters for oversampling is based on each cluster's proportion of minority and majority instances. By default

---

## 3. q009 (factual, anomaly_detection)

**Question:** How do autoencoders detect anomalies in data?

**Generated answer:**

Autoencoders detect anomalies in data by learning an identity function within multiple hidden layers to reconstruct the input data [1901.03407, Autoencoders]. When trained solely on normal data instances (which are the majority in anomaly detection tasks), autoencoders fail to reconstruct the anomalous data samples, resulting in a high reconstruction error. Data samples that produce a large residual error are considered outliers. This approach relies on the principle that autoencoders learn the latent representation of the input data, and anomalies manifest as high reconstruction errors when compared to the learned representation [1901.03407, Autoencoders].

**Evidence given to the model:**

**Evidence 1** -- paper_id: `1901.03407`, paper_title: "Deep Learning for Anomaly Detection: A Survey", section_title: "Autoencoders"

> Autoencoders with single layer along with a linear activation function are nearly equivalent to Principal Component Analysis (PCA) (Pearson [1901]). While PCA is restricted to a linear dimensionality reduction, auto encoders enable both linear or nonlinear tranformations (Liou et al. [2008(Liou et al. [ , 2014]]). One of the popular applications of Autoencoders is anomaly detection. Autoencoders are also referenced by the name Replicator Neural Networks (RNN) (Hawkins et al. [2002], Williams et al. [2002]). Autoencoders represent data within multiple hidden layers by reconstructing the input data, effectively learning an identity function. The autoencoders, when trained solely on normal data instances ( which are the majority in anomaly detection tasks), fail to reconstruct the anomalous data samples, therefore, producing a large reconstruction error. The data samples which produce high residual errors are considered outliers. Several variants of autoencoder architectures are proposed as illustrated in Figure 13 produce promising results in anomaly detection. The choice of autoencoder architecture depends on the nature of data, convolution networks are preferred for image datasets while Long short-term memory (LSTM) based models tend to produce good results for sequential data. Efforts to combine both convolution and LSTM layers where the encoder is a convolutional neural network (CNN) and decoder is a multilayer LSTM network to reconstruct input images are shown to be effective in detecting anomalies within data. The use of combined models such as Gated recurrent unit autoencoders (GRU-AE), Convolutional neural networks autoencoders (CNN-AE), Long short-term memory (LSTM) autoencoder (LSTM-AE) eliminates the need for preparing hand-crafted features and facilitates the use of raw data with minimal preprocessing in anomaly detection tasks. Although autoencoders are simple and effective architectures for outlier detection, the performance gets degraded due to noisy training data (Zhou and Paffenroth [2017]).

12 Relative Strengths and Weakness : Deep Anomaly Detection Methods and anomalous instances. The computational complexity of supervised DAD technique is a key aspect, especially when the technique is applied to a real domain

**Evidence 2** -- paper_id: `2211.05244`, paper_title: "Deep Learning for Time Series Anomaly Detection: A Survey", section_title: "Autoencoder (AE)"

> . Autoencoders (AEs), also known as auto-associative neural networks [105], are widely used in MTS anomaly detection for their nonlinear dimensionality reduction capabilities [150,203]. Recent advancements in deep learning have focused on learning low-dimensional representations (encoding) using AEs [16,81].

AEs consist of an encoder and a decoder (see Fig. 10a). The encoder converts input into a low-dimensional representation, and the decoder reconstructs the input from this representation. The goal is to achieve accurate reconstruction and minimise reconstruction error. This process is summarised as follows:

𝑍 𝑡 -𝑤:𝑡 = 𝐸𝑛𝑐 (𝑋 𝑡 -𝑤:𝑡 , 𝜙), X𝑡 -𝑤:𝑡 = 𝐷𝑒𝑐 (𝑍 𝑡 -𝑤:𝑡 , 𝜃 )

where 𝑋 𝑡 -𝑤:𝑡 is a sliding window of input data,

To improve representation, techniques such as Sparse Autoencoder (SAE) [137], Denoising Autoencoder (DAE) [174],

and Convolutional Autoencoder (CAE) [139] are used. The anomaly score of a window in an AE-based model is defined based on the reconstruction error:

There are several papers in this category in our study. Sakurada and Yairi [150] shows how AEs can be used for dimensionality reduction in MTS as a preprocessing step for anomaly detection. They treat each data sample at each time index as independent, disregarding the time sequence. Even though AEs already perform well without temporal information, they can be further boosted by providing current and past samples. The authors compare linear PCA, Denoising Autoencoders (DAEs), and kernel PCA, finding that AEs can detect anomalies that linear PCA is incapable of detecting. DAEs further enhance AEs. Additionally, AEs avoid the complex computations of kernel PCA without losing quality in detection. DAGMM (Deep Autoencoding Gaussian Mixture Model) [203]

**Evidence 3** -- paper_id: `1901.03407`, paper_title: "Deep Learning for Anomaly Detection: A Survey", section_title: "Semi-supervised deep anomaly detection"

> The labels of normal instances are far more easy to obtain than anomalies, as a result, semi-supervised DAD techniques are more widely adopted, these techniques leverage existing labels of single (normally positive class) to separate outliers. One common way of using deep autoencoders in anomaly detection is to train them in a semi-supervised way on data samples with no anomalies. With sufficient training samples, of normal class autoencoders would produce low reconstruction errors for normal instances, over unusual events (Wulsin et al. [2010], Nadeem et al. [2016], Song et al. [2017]). We consider a detailed review of these methods in Section 10.2.

Figure 6: Taxonomy based on the type of deep learning models for anomaly detection.

**Evidence 4** -- paper_id: `1901.03407`, paper_title: "Deep Learning for Anomaly Detection: A Survey", section_title: "Unsupervised Deep Anomaly Detection"

> Unsupervised DAD is an essential area of research in both fundamental machine learning research and industrial applications. Several deep learning frameworks that address challenges in unsupervised anomaly detection are proposed and shown to produce a state-of-the-art performance as illustrated in Table 22. Autoencoders are the fundamental unsupervised deep architectures used in anomaly detection (Baldi [2012]).

Assumptions: The deep unsupervised models proposed for anomaly detection rely on one of the following assumptions to detect outliers:

• The "normal" regions in the original or latent feature space can be distinguished from "anomalous" regions in the original or latent feature space. • The majority of the data instances are normal compared to the remainder of the data set.

• Unsupervised anomaly detection algorithm produces an outlier score of the data instances based on intrinsic properties of the data-set such as distances or densities. The hidden layers of deep neural network aim to capture these intrinsic properties within the dataset (Goldstein and Uchida [2016]).

Computational Complexity: The autoencoders are the most common architecture employed in outlier detection with quadratic cost, the optimization problem is non-convex, similar to any other neural network architecture. The computational complexity of model depends on the number of operations, network parameters, and hidden layers. However, the computational complexity of training an autoencoder is much higher than traditional methods such as Principal Component Analysis (PCA) since PCA is based on matrix decomposition (Meng et al. [2018], Parchami et al. [2017]).

Advantages and Disadvantages: The advantages of unsupervised deep anomaly detection techniques are as follows:

• Learns the inherent data characteristics to separate normal from an anomalous data point. This technique identifies commonalities within the data and facilitates outlier detection. • Cost effective technique to find the anomalies since it does not require annotated data for training the algorithms.

The significant disadvantages of unsupervised deep anomaly detection techniques are:

• Often it is challenging to learn commonalities within data in a complex and high dimensional space.

• While using autoencoders the choice of right degree of compression, i.e., dimensionality reduction is often an hyper-parameter that requires tuning for

**Evidence 5** -- paper_id: `2002.03665`, paper_title: "AnomalyDAE: Dual autoencoder for anomaly detection on attributed networks", section_title: "INTRODUCTION"

> Attributed networks [1] are ubiquitous in the real world such as social networks [2], communication networks [3], and product co-purchase networks [4], in which each node is associated with a rich set of attributes or characteristics, in addition to the raw network topology.

Corresponding authors: Fengbin Zhang, Zuoyong Li. Anomaly detection on attribute networks aims at finding nodes whose patterns or behaviors significantly deviate from the reference nodes, which has a broad impact on various domains such as network intrusion detection [5], system fault diagnosis [6], and social spammer detection [7]. Recently, there is a growing interest in researches about anomaly detection on attributed networks. Some of them study the problem of community-level anomalies detection by comparing the current node with other reference nodes within the same community [8] or measuring the quality of connected subgraphs [9]. Some of them conduct anomaly analysis through subspace selection of node feature [10,11]. While some recent residual analysis based methods attempt to find anomalies by assuming that anomalies cannot be approximated from other reference nodes [12,13].

Although above mentioned algorithms had their fair share of success, these methods either suffer from severe computational overhead caused by shallow learning mechanisms and subspace selection, or neglect the complex interactions between nodes and attributes by only learning the representations for nodes [14], while interactions between two different modality sources are of great importance for anomaly detection task to capture both structure and attribute induced anomalies. To alleviate the above-mentioned problems, in this paper, we propose a deep joint representation learning framework for anomaly detection through a dual autoencoder (AnomalyDAE), which captures the complex interactions between the network structure and node attribute for highquality embeddings. Different from [14], which employs one single graph convolutional network (GCN) [15] based encoder for node embedding, AnomalyDAE consists of a structure autoencoder and an attribute autoencoder to learn the latent representation of nodes and attributes jointly by reconstructing the original network topologies and node attributes respectively. Then, anomalies in the network are detected by measuring the reconstruction errors of nodes from both the structure and attribute perspectives.

In sum, the main contributions of this paper are as follows:

---

## 4. q011 (factual, anomaly_detection)

**Question:** How does the paper define a static attributed graph for anomaly detection purposes?

**Generated answer:**

Static attributed graphs are defined as graphs that comprise a node set \( V \), an edge set \( E \), and an attribute set \( X \). Each node is associated with a fixed attribute vector, represented by the attribute matrix \( X = [x_i]_{n \times k} \), where \( x_i \) is the attribute vector associated with node \( v_i \) and \( k \) is the vector's dimension. This structure is described in [2106.07178, ANOMALOUS NODE DETECTION (ANOS ND)].

**Evidence given to the model:**

**Evidence 1** -- paper_id: `2106.07178`, paper_title: "A Comprehensive Survey on Graph Anomaly Detection with Deep Learning", section_title: "PRELIMINARIES"

> In this section, we provide definitions of different types of graphs mostly used in node/edge/sub-graph-level anomaly detection (Section 3 to Section 7). For consistency, we have followed the conventional categorization of graphs as in existing works [25], [48], [52] and categorize them as static graphs, dynamic graphs, and graph databases. Unless otherwise specified, all graphs mentioned in the following sections are static. Meanwhile, as graph-level anomaly detection is discussed far away on page 13, to enhance readability, the definition for the graph database is given closer to the material in Section 8.

Definition 1 (Plain Graph). A static plain graph G = {V, E} comprises a node set V = {v i } n 1 and an edge set E = {e i,j } where n is the number of nodes and e i,j = (v i , v j ) denotes an edge between nodes v i and v j . The adjacency matrix A = [a i,j ] n×n restores the graph structure, where a i,j = 1 if node v i and v j is connected, otherwise a i,j = 0.

Definition 2 (Attributed Graph). A static attributed graph G = {V, E, X} comprises a node set V , an edge set E and an attribute set X. In an attributed graph, the graph structure follows the definition in Definition 1. The attribute matrix X = [x i ] n×k consists of nodes' attribute vectors, where x i is the attribute vector associated with node v i and k is the vector's dimension. Hereafter, the terms attribute and feature are used interchangeably.

Definition 3 (Dynamic Graph). A dynamic graph G(t) = {V (t), E(t), X v (t), X e (t)} comprises nodes and edges changing overtime. V (t) is the nodes set in the graph at a specific time step t, E(t) is the corresponding edge set, X v (t) and X e (t) are the node attribute matrix and edge attribute matrix at time step t in the graph if existed.

In reality, the nodes or edges might also be associated

**Evidence 2** -- paper_id: `2106.07178`, paper_title: "A Comprehensive Survey on Graph Anomaly Detection with Deep Learning", section_title: "ANOMALOUS NODE DETECTION (ANOS ND)"

> Anomalous nodes are commonly recognized as individual nodes that are significantly different from others. In real-world applications, these nodes often represent abnormal objects that appear individually, such as a single network intruder in computer networks, an independent fraudulent user in online social networks or a specific fake news on social media. In this section, we specifically focus on anomalous node detection in static graphs. The reviews on dynamic graphs can be found in Section 4. Table 2 at the end of Section 4 provides a summary of techniques reviewed for ANOS ND.

When detecting anomalous nodes in static graphs, the differences between anomalies and regular nodes are mainly drawn from the graph structural information and nodes/edges' attributes [41], [72]- [74]. Given prior knowledge (i.e., community structure, attributes) about a static graph, anomalous nodes can be further categorized into the following three types: In Fig. 3, node 14 is a global anomaly because its 4th feature value is 1 while all other nodes in the graph have the value of 0 for the corresponding feature. Nodes 5, 6, and 11 are identified as structural anomalies because they have links with other communities while other nodes in their community do not form cross-community links. Nodes 2 and 7 are community anomalies because their feature values are different from others in the communities they belong to.

**Evidence 3** -- paper_id: `2002.03665`, paper_title: "AnomalyDAE: Dual autoencoder for anomaly detection on attributed networks", section_title: "INTRODUCTION"

> Attributed networks [1] are ubiquitous in the real world such as social networks [2], communication networks [3], and product co-purchase networks [4], in which each node is associated with a rich set of attributes or characteristics, in addition to the raw network topology.

Corresponding authors: Fengbin Zhang, Zuoyong Li. Anomaly detection on attribute networks aims at finding nodes whose patterns or behaviors significantly deviate from the reference nodes, which has a broad impact on various domains such as network intrusion detection [5], system fault diagnosis [6], and social spammer detection [7]. Recently, there is a growing interest in researches about anomaly detection on attributed networks. Some of them study the problem of community-level anomalies detection by comparing the current node with other reference nodes within the same community [8] or measuring the quality of connected subgraphs [9]. Some of them conduct anomaly analysis through subspace selection of node feature [10,11]. While some recent residual analysis based methods attempt to find anomalies by assuming that anomalies cannot be approximated from other reference nodes [12,13].

Although above mentioned algorithms had their fair share of success, these methods either suffer from severe computational overhead caused by shallow learning mechanisms and subspace selection, or neglect the complex interactions between nodes and attributes by only learning the representations for nodes [14], while interactions between two different modality sources are of great importance for anomaly detection task to capture both structure and attribute induced anomalies. To alleviate the above-mentioned problems, in this paper, we propose a deep joint representation learning framework for anomaly detection through a dual autoencoder (AnomalyDAE), which captures the complex interactions between the network structure and node attribute for highquality embeddings. Different from [14], which employs one single graph convolutional network (GCN) [15] based encoder for node embedding, AnomalyDAE consists of a structure autoencoder and an attribute autoencoder to learn the latent representation of nodes and attributes jointly by reconstructing the original network topologies and node attributes respectively. Then, anomalies in the network are detected by measuring the reconstruction errors of nodes from both the structure and attribute perspectives.

In sum, the main contributions of this paper are as follows:

**Evidence 4** -- paper_id: `2409.09957`, paper_title: "Deep Graph Anomaly Detection: A Survey and New Perspectives", section_title: "III. CATEGORIZATION OF DEEP GAD"

> A. Preliminaries GAD aims to recognize the anomaly instances in graph data that may vary from nodes, edges to subgraphs by learning an anomaly scoring function. Traditional GAD methods achieve anomaly detection using matrix decomposition and residual analysis [4]. However, their performance is often bottlenecked due to the lack of representation power to capture the rich structure-attribute semantics of the graph data and to handle high-dimensional node attributes. In recent years, GNNs have been widely used in GAD due to their powerful representation learning ability. Some representative GNNs like GCN [55], GraphSage [39], and GCL [139] attract much attention in node representation learning in graphs. These GNNs can be leveraged to learn the expressive representation of different graph instances for GAD.

Definition and Notation. In this section, we introduce the definitions and notations used throughout the paper. We denote a graph by G = (V, E) where V and E denote the node set and edge set respectively. For the graph G, we use X ∈ R N ×M to denote the matrix of node attributes and x i ∈ R M is the attribute vector of v i ∈ V, and A ∈ {0, 1} N ×N is the adjacency matrix of G with A ij = 1 iff (v i , v j ) ∈ E, where N is the number of node.

Problem Statement. GAD can be divided into anomaly detection at the node-level, edge-level, sub-graph level and graph-level settings. The node-, edge-and subgraph-level AD tasks are typically performed within a single large graph G, where the input samples are nodes v ∈ G, edges e ∈ G, and subgraphs s ⊂ G, respectively. For the graph-level AD task, the input samples are a set of graphs G = {G 1 , G 2 , • • • }. For the sake of simplicity and generality across different levels of GAD, we uniformly denote the input samples as o, i.e., o can denote a node v, an edge e, a subgraph s, or a full graph G, depending on their use in specific algorithms or models. Then GAD aims

**Evidence 5** -- paper_id: `2002.03665`, paper_title: "AnomalyDAE: Dual autoencoder for anomaly detection on attributed networks", section_title: "NOTATIONS AND PROBLEM STATEMENT"

> In this section, we formally define the frequently-used notations and the studied problem. The notations used in this paper are summarized in Table 1.

Definition 1. Attributed Network G = {V, E, X} is defined as an undirected graph with M=|V| nodes and |E| edges, each of nodes is associated with a N=|X| dimension attribute.

Problem 1. Given an attributed network G = {V, E, X}, our goal is to detect the nodes that are rare and differ significantly from the majority of the reference nodes in terms both the structure and attribute information of the nodes. More formally, we aim to learn a score function f : V i → y i ∈ R, to classify sample x i based on the threshold λ:

where y i denotes the label of sample x i , with 0 being the normal class and 1 the anomalous class.

1 https://github.com/haoyfan/AnomalyDAE

---

## 5. q012 (comparative, fraud_detection)

**Question:** What are the trade-offs between supervised and unsupervised approaches to credit card fraud detection?

**Generated answer:**

The trade-offs between supervised and unsupervised approaches to credit card fraud detection can be summarized as follows:

- **Supervised Learning**: 
  - **Advantages**: Supervised learning models, especially deep neural networks, achieve very promising classification performance given sufficient training data. The advantage of supervised learning is being capable to achieve very promising results given sufficient training data. 
  - **Disadvantages**: Supervised learning is dramatically affected by the data imbalance issue and the data labeling processing can be time-consuming and labor intensive, especially in scenarios with imbalanced datasets, where fraudulent transactions are much less than non-fraudulent ones. This delay is exacerbated by the fact that transaction data needs to be labeled after several days even a month.
  
- **Unsupervised Learning**: 
  - **Advantages**: Unsupervised learning does not require balanced label data, making it suitable for credit card fraud detection. It is able to learn the normal data distribution and determine whether an unknown test sample is normal or abnormal. Additionally, unsupervised learning can be updated in low latency by using online unlabeled data in banks and financial institutes, making it more suitable for real-time fraud detection.
  - **Disadvantages**: Although unsupervised learning is not as attractive as supervised learning, it is not suitable for scenarios where labeled data is unavailable. Moreover, unsupervised learning methods may not perform as well as supervised ones in terms of accuracy and precision, especially in the presence of class imbalance.

In summary, supervised learning is superior when labeled data is available and sufficient, but it suffers from the issue of data imbalance and labeling latency. Unsupervised learning, while not as accurate, can be a viable alternative when labeled data is insufficient or difficult to obtain. The choice between supervised and unsupervised learning depends on the availability of labeled data and the severity of the class imbalance in the specific context of credit card fraud detection.

**Evidence given to the model:**

**Evidence 1** -- paper_id: `1904.10604`, paper_title: "A Comparison Study of Credit Card Fraud Detection: Supervised versus Unsupervised", section_title: "Discussions"

> In credit card fraud detection, supervised learning aims to train a binary classification model to distinguish between fraudulent and non-fraudulent instances by feeding labeled data, while unsupervised learning is intended to model data distribution of one class and determine whether a test sample belongs to this class or not. In this section, we will discuss the pros and cons of both supervised and unsupervised learning.

Assuming there are sufficient labeled data, supervised learning models, especially for deep neural networks, are able to achieve very promising classification performance. For example, AlexNet (Krizhevsky, Sutskever, and Hinton 2012) significantly reduce error rates for image classification on a large-scale image dataset with more than 1 million labeled images. However, in credit card fraud detection, the training data in two classes are dramatically imbalanced. The fraudulent transactions are much less than the non-fraudulent ones. As a result, the trained classifier will be biased by the majority class whereas it should pay more attention to the minority one. Another issue for supervised learning is that transaction data could only be labeled after several days even a month. This kind of verification latency (Krivko 2010) would yield the delay for updating the supervised model. To summarize, the advantage of supervised learning is being capable to achieve very promising results given sufficient training data, while the disadvantage is being dramatically affected by the data imbalance issue and the data labeling processing.

Although unsupervised learning is not so attractive as the supervised one, it is suitable for credit card fraud detection as it does not require balanced label data. For example, the AnoGAN model (Schlegl et al. 2017) is able to learn the normal data distribution and indicate whether an unknown test data is normal or abnormal by using their proposed anomaly scoring scheme. This sort of unsupervised learning model would be more prominent if label data is insufficient and data imbalance is severe. Another advantage for unsupervised learning is that a fraudulent credit card use could be detected promptly because the unsupervised model can be updated in low latency by using online unlabeled data in banks and financial institutes. For example, one of unsupervised learning models, Self-Organizing Map (SOM

**Evidence 2** -- paper_id: `1904.10604`, paper_title: "A Comparison Study of Credit Card Fraud Detection: Supervised versus Unsupervised", section_title: "Introduction"

> Quinlan 1986) and Random Forest (RF) (Breiman 2001), while the unsupervised learning methods contain One-Class SVM (OCSVM) (Schölkopf et al. 2000), Auto-Encoder (AE) (Deng et al. 2010), Restricted Boltzmann Machine (RBM) (Sutskever, Hinton, and Taylor 2009), and Generative Adversarial Networks (GAN) (Goodfellow et al. 2014). The supervised learning models leverage transaction labels to train classifiers that are able to distinguish between normal and abnormal transactions. In contrast, the unsupervised learning models use unlabeled data for training to capture normal data distribution and then determine whether an unknown test sample is normal or abnormal. As labeling data is time-consuming and labor intensive, labeled data is very expensive, especially when abnormal samples are much smaller than normal one. In this case, the unsupervised learning models would be more useful than the supervised one.

The main contribution of this paper is that we comprehensively studied both supervised and unsupervised learning models for credit card fraud detection and evaluate these machine learning algorithms on a Kaggle credit card trans-action dataset in a supervised vs unsupervised way. According to our best knowledge, we are the first to conduct this sort of comparison study between supervised and unsupervised learning on credit card fraud detection.

**Evidence 3** -- paper_id: `2303.06514`, paper_title: "Credit Card Fraud Detection Using Enhanced Random Forest Classifier for Imbalanced Data", section_title: "II."

>  is typically seen as a data mining classification challenge, where the classification of credit card transactions as legal or fraudulent must be done correctly [14], [15].

Typically, there are two different ways for credit card fraud detection in the real world. Firstly, using data mining to manually detect fraud, which is an inaccurate and time-consuming process. The second one is the use of rule-based systems also known as machine learning techniques or Expert systems which are used to store and modify fraud knowledge in order to interpret the information in a meaningful way to combat fraud events. These expert systems can be classified into supervised, unsupervised, and semi-supervised [16]. In order to categorize new transactions as fraudulent or legitimate in supervised fraud detection methods, models are estimated based on samples of fraudulent and legitimate transactions, whereas in unsupervised fraud detection, outliers' transactions are identified as potential examples of fraudulent transactions [17]. While combining both supervised and unsupervised is called a semi-supervised technique. Many studies implement the random forest algorithm to solve the issue in the hand. For example, a brief study conducted by [18], [19] according to these studies, their classifier has an accuracy of 90%, and 98.6% respectively for detecting fraud and non-fraud transactions. In the study of [20], the behavior characteristics of normal and fraud transactions are trained using two different types of random forests algorithms which differ in their underlying classifiers, the best algorithm gains an accuracy of 96.77%, precision, recall, and F1 score of 89.46%, 95.27%, and 96.1% respectively. In the study [21], the researchers compare many algorithms for fraud detection. The results show that the random forest classifier accuracy was 99.7%, precision, recall, and F1 score for class 1 which indicates the fraud transactions were 31%, 89%, and 46% respectively. Another comparative study [22] investigates different classification algorithms for highly skewed dataset namely logistic regression, random forest, decision trees, and naïve Bayes. According to the results, the random forest classifier has the best performance with an accuracy of 96.77%, precision of 100%, recall of 91.

**Evidence 4** -- paper_id: `1904.10604`, paper_title: "A Comparison Study of Credit Card Fraud Detection: Supervised versus Unsupervised", section_title: "Introduction"

> Credit card fraud detection has recently become an active research topic with the exploting growth of big data and AI techniques. Also, it plays an important role in banks as it would help to reduce loss caused by fraudulent transactions. Although many proposed methods (Zareapoor and Shamsolmoali 2015;Randhawa et al. 2018) have achieved promising results, it is still very challenging to accurately and promptly detect credit card fraudulent transactions due to dramatic data imbalance and large variations of fraud transactions.

Both supervised and unsupervised learning have been investigated in credit card fraud detection. For example, a combination of multiple learned fraud detectors (Chan et al. 1999) is proposed under a so-called "cost model" to solve the problem of skewed distribution for training data. In contrast, an unsupervised method (Bolton, Hand, and others 2001) is proposed to detect changes in behavior of usual credit card transactions rather than relying on labels of fraudulent historical transaction data. Also, some surveys have comprehensively studied machine learning techniques applied to credit card fraud detection. For example, the survey (Zojaji et al. 2016) reviews the techniques, datasets and evaluation criteria in credit card fraud detection. However, no one has evaluated machine learning models and compared credit card fraud detection performance in a supervised vs unsupervised manner.

In this paper, we evaluate 5 supervised learning models and 4 unsupervised learning models on a Kaggle credit card transaction dataset. The supervised learning models include Support Vector Machines (SVM) (Cortes and Vapnik 1995), K-Nearest Neighbors (KNN) (Altman 1992), Extreme Gradient Boosting (XGB) (Chen et al. 2015), Logistic Regression (LR) (Neter et al. 1996), Decision Tree (DT) (Quinlan 1986) and Random Forest (RF) (Breiman 2001), while the unsupervised learning methods contain One-Class SVM (OCSVM) (Schölkopf et al. 2000), Auto-Encoder (AE) (Deng et al. 2010),

**Evidence 5** -- paper_id: `1904.10604`, paper_title: "A Comparison Study of Credit Card Fraud Detection: Supervised versus Unsupervised", section_title: "Conclusions"

> In this paper, we conduct a comparison study for credit card fraud detection in a supervised vs unsupervised manner by evaluating 10 machine learning models on a Kaggle dataset with credit card transactions data. The label availability and the data imbalance restrict the supervised learning performance dramatically, while the unsupervised one does not have these bottlenecks. Moreover, some unsupervised learning methods, e.g., GAN, have recently received more attentions from the community and also achieved very promising results. In futures, we will focus on using GAN models to improve the performance of credit card fraud detection.

---

## 6. q015 (comparative, anomaly_detection)

**Question:** What are the main strengths and weaknesses of traditional anomaly detection methods compared to deep learning approaches?

**Generated answer:**

The provided evidence does not contain sufficient information to answer this question.

**Evidence given to the model:**

**Evidence 1** -- paper_id: `2007.02500`, paper_title: "Deep Learning for Anomaly Detection: A Review", section_title: "Deep Detection of Complex Anomalies"

> Most deep anomaly detection methods focus on point anomalies, showing substantially better performance than traditional methods. However, deep models for conditional/group anomalies have been significantly less explored. Deep learning has superior capability in capturing complex temporal/spatial dependence and learning representations of a set of unordered data points; it is important to explore whether deep learning could also gain similar success in detecting such complex anomalies. Novel neural network layers or objectives functions may be required.

Similar to traditional methods, current deep anomaly detection mainly focus on single data sources. Multimodal anomaly detection is a largely unexplored research area. It is difficult for traditional approaches to bridge the gap presented by those multimodal data. Deep learning has demonstrated tremendous success in learning feature representations from different types of raw data for anomaly detection [37,65,91,112,135]; it is also able to concatenate the representations from different data sources to learn unified representations [49], so deep approaches present important opportunities of multimodal anomaly detection.

**Evidence 2** -- paper_id: `2012.02364`, paper_title: "Deep Learning for Medical Anomaly Detection -- A Survey", section_title: "D. Our Contributions"

> Although several recent survey articles [3], [2] on anomaly detection have briefly touched upon the medical anomaly detection domain, and despite numerous survey papers published on specific medical application domains [12], [13], [14], [15], [16], there is no systematic review of deep learning based medical anomaly detection techniques which would allow readers to compare and contrast the strengths and weakness of different deep learning techniques, and leverage those findings for different medical application domains. Tab. I summarises these limitations. This paper directly addresses this need and contributes a thorough theoretical analysis of popular deep learning model architectures, including convolutional neural networks, recurrent neural networks, generative adversarial networks, auto encoders, and neural memory networks; and their application to medial anomaly detection. Furthermore, we extensively analyse different model training strategies, including unsupervised learning, supervised learning and multi-task learning. Moreover, this paper provides a comprehensive overview of deep model interpretation strategies that can be used to interpret model decisions. This analysis systematically illustrates how these methods generates model agnostic interpretations, and the limitations of these methods when applied to medical data.

Finally, this review details the limitations of existing deep medical anomaly detection approaches and lists key research directions, inspiring readers to direct their future investigations towards generalisable and interpretable deep medical anomaly detection frameworks, as well as probabilistic and causal approaches which may reveal cause and effect relationships within the data.

**Evidence 3** -- paper_id: `2007.02500`, paper_title: "Deep Learning for Anomaly Detection: A Review", section_title: "INTRODUCTION"

> Anomaly detection, a.k.a. outlier detection or novelty detection, is referred to as the process of detecting data instances that significantly deviate from the majority of data instances. Anomaly detection has been an active research area for several decades, with early exploration dating back as far as to 1960s [52]. Due to the increasing demand and applications in broad domains, such as risk management, compliance, security, financial surveillance, health and medical risk, and AI safety, anomaly detection plays increasingly important roles, highlighted in various communities including data mining, machine learning, computer vision and statistics. In recent years, deep learning has shown tremendous capabilities in learning expressive representations of complex data such as high-dimensional data, temporal data, spatial data and graph data, pushing the boundaries of different learning tasks. Deep learning for anomaly detection, deep anomaly detection for short, aim at learning feature representations or anomaly scores via neural networks for the sake of anomaly detection. A large number of deep anomaly detection methods have been introduced, demonstrating significantly better performance than conventional anomaly detection on addressing challenging detection problems in a variety of real-world applications. This work aims to provide a comprehensive review of this area. We first discuss the problem nature of anomaly detection and anomalies. For example, in video surveillance, the abnormal events robbery, traffic accidents and burglary are visually highly different.

• Rarity and class imbalance. Anomalies are typically rare data instances, contrasting to normal instances that often account for an overwhelming proportion of the data. Therefore, it is difficult, if not impossible, to collect a large amount of labeled abnormal instances. This results in the unavailability of large-scale labeled data in most applications. The class imbalance is also due to the fact that misclassification of anomalies is normally much more costly than that of normal instances. • Diverse types of anomaly. Three completely different types of anomaly have been explored [28]. Point anomalies are individual instances that are anomalous w.r.t. the majority of other individual instances, e.g., the abnormal health indicators of a patient. Conditional anomalies, a.k.a. contextual anomalies, also refer to individual anomalous instances but in a specific context, i.e., data instances are anomalous in the specific context, otherwise normal.

The contexts can be

**Evidence 4** -- paper_id: `2503.13195`, paper_title: "Deep Learning Advancements in Anomaly Detection: A Comprehensive Survey", section_title: "D. Summary and Insights"

> This section introduces three types of deep learning-based AD methods: reconstruction-based, prediction-based, and hybrid approaches. Reconstruction-based methods are particularly effective in handling high-dimensional and unsupervised data by learning intrinsic patterns and identifying deviations through reconstruction errors. Prediction-based methods excel at modeling temporal dependencies in time-series data, enabling the detection of unexpected patterns in dynamic environments. Hybrid approaches combine these strengths to address complex scenarios where multiple anomaly types coexist. Notably, these methods demonstrate the power of deep learning in capturing intricate patterns and dependencies that traditional methods often miss, making them indispensable for tackling diverse and challenging AD tasks.

**Evidence 5** -- paper_id: `2207.03820`, paper_title: "Deep Learning for Anomaly Detection in Log Data: A Survey", section_title: "I. INTRODUCTION"

>  types of anomalies can be detected under which circumstances. Regarding scientific evaluations, we particularly pay attention to relevant aspects of experiment design, including data sets, metrics, and reproducibility, to point out deficiencies in prevalent evaluation strategies and suggest remedies. Finally, our study also aims to create a work of reference and establish a starting point for future research. We point out that this survey does not quantitatively compare detection performances of the reviewed approaches as only few open-source implementations are available and comparisons of these approaches are already presented in other surveys [9], [10]. In alignment with the aforementioned goals we formulate the research questions of this survey as follows:

RQ1: What are the main challenges of log-based anomaly detection with deep learning? RQ2: What state-of-the-art deep learning algorithms are typically applied? RQ3: How is log data pre-processed to be ingested by deep learning models? RQ4: What types of anomalies are detected and how are they identified as such? RQ5: How are the proposed models evaluated? RQ6: To what extent do the approaches rely on labeled data and support incremental learning? RQ7: To what extent are the presented results reproducible in terms of availability of source code and used data?

The remainder of this paper is structured as follows. Section II first explains the terms deep learning, log data, and anomaly detection, and then provides an overview of common challenges. We explain our methodology for selecting relevant publications and carrying out the survey in Sect. III. Section IV presents all results of our survey in detail. We discuss these results and answer our research questions in Sect. V. Finally, Sect. VI concludes this paper.

---

## 7. q016 (factual, anomaly_detection)

**Question:** What criticism does this paper raise about standard time-series anomaly detection benchmark datasets?

**Generated answer:**

The provided evidence does not contain sufficient information to answer this question.

**Evidence given to the model:**

**Evidence 1** -- paper_id: `2009.13807`, paper_title: "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress", section_title: "Related Work"

> The literature on anomaly detection is vast [9], [10] with a particular increase in works in just the last three to five years [2], [4], [5], [6], [7], [11], [12], [13], [14], [15]. We refer the interested reader to [10] which offers the reader a detailed review and taxonomy.

Almost all these works test on one or more public datasets created by a handful of groups, including Yahoo [5], Numenta [6], NASA [2] or OMNI [3]. Some papers test on these public datasets in addition to a private dataset. In many cases, the authors do not even show a plot of any data from the private datasets. Thus, here we can clearly make no claims about such private datasets, other than to note that the use of private datasets thwarts the community's laudable move to reproducibility. In addition, the use of private datasets will always be accompanied by the possibility of unconscious cherry-picking that the reader or the reviewer will never know about.

There is a strong implicit assumption that doing well on one of the public datasets is a sufficient condition to declare an anomaly detection algorithm useful (and there-fore warrant publication or patenting). Indeed, this assumption is stated explicitly in many works, for example Huang [16] notes "(The Yahoo) A1Benchmark is undoubtedly a good time-series dataset for testing the general effectiveness of an anomaly detection method", and Gao et al. [17] gush that "Yahoo data set has a good coverage of different varieties of anomalies in time series, such as seasonality, level change, variance change and their combinations." However, we are not aware of any work that has treated this assumption critically.

In the following four sections, we will introduce four issues with these public datasets that we believe throws doubt on the assumption that they are suitable for comparing algorithms or gauging progress in time series anomaly detection.

**Evidence 2** -- paper_id: `2009.13807`, paper_title: "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress", section_title: "INTRODUCTION"

> IME series anomaly detection has been a perennially important topic in data science, with papers dating back to the dawn of computer science [1]. However, in the last five years there has been an explosion of interest in this topic, with at least one or two papers on the topic appearing each year in virtually every database, data mining and machine learning conference, including SIGKDD [2], [3], ICDM [4], ICDE, SIGMOD, VLDB, etc.

A large fraction of this increase in interest seems to be largely driven by researchers anxious to transfer the considerable success of deep learning in other domains and from other time series tasks such as classification.

Most of these papers test on one or more of a handful of popular benchmark datasets, created by Yahoo [5], Numenta [6], NASA [2] or Pei's Lab (OMNI) [3], etc. In this work we make a surprising claim. The majority of the individual exemplars in these datasets suffer from one or more of four flaws. These flaws are triviality, unrealistic anomaly density, mislabeled ground truth and run-to-failure bias. Because of these four flaws, we believe that most published comparisons of anomaly detection algorithms may be unreliable. More importantly, we believe that much of the apparent progress in recent years may be illusionary.

For example, Qiu et al. [7] introduce a "novel anomaly detector for time-series KPIs based on supervised deep-learning models with convolution and long short-term memory (LSTM) neural networks, and a variational auto-encoder (VAE) oversampling model." This description sounds like it has many "moving parts", and indeed, the dozen or so explicitly listed parameters include: convolution filter, activation, kernel size, strides, padding, LSTM input size, dense input size, softmax loss function, window size, learning rate and batch size. All of this is to demonstrate "accuracy exceeding 0.90 (on a subset of the Yahoo's anomaly detection benchmark datasets)." However, as we will show, much of the results of this complex approach can be duplicated with a single line of code and a few minutes of effort.

This "one-line-of-code"

**Evidence 3** -- paper_id: `2009.13807`, paper_title: "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress", section_title: "CONCLUSIONS"

> We have shown that the most commonly used benchmarks for anomaly detection have flaws that make them unsuitable for evaluating or comparing anomaly detection algorithms. On a more positive note, we have introduced a new set of benchmark datasets that is largely free of the current benchmark's flaws [23]. However, we do not regard this work as the last word on the matter. Ideally, a committee or a workshop at a conference should gather many diverse viewpoints on these issues, and draft recommendations for the creation of a crowdsourced set of benchmark datasets. We hope this paper will go some way to prod the community into action.

**Evidence 4** -- paper_id: `2009.13807`, paper_title: "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress", section_title: "INTRODUCTION"

>  contribution if the authors released a statement to the effect of "we converted all files to JPEG format, and all images to 16-bit B/W, and reran the experiments getting similarly good results. Moreover, we are confident that our new publicly released dataset will now not yield to a single line of code algorithm". This is a perfect analogy of our one-line-of-code argument. Our ability to produce "one-liners" for most datasets does not mean that the original papers that tested on these datasets are not making a contribution. However, at a minimum it does strongly suggest that the community needs to regroup, and test on new datasets that would generally stump trivial one-line solutions.

Before continuing it is important to note that our discussion of some issues with the benchmark datasets should in no way be interpreted as criticism of the original introducer of these datasets. These groups have spent tremendous time and effort to make a resource available to the entire community and should rightly be commended. It is simply the case that the community must be aware of the severe limitations of these datasets, and the limitations of any research efforts that rely upon them.

**Evidence 5** -- paper_id: `2506.18046`, paper_title: "TAB: Unified Benchmarking of Time Series Anomaly Detection Methods", section_title: "CONCLUSIONS"

> To enable accurate comparison of various TSAD methods, this paper introduces TAB, a unified time series anomaly detection benchmark. First, TAB includes 1,635 univariate time series and 29 multivariate datasets, spanning multiple domains. Second, TAB incorporates state-of-the-art time series anomaly detection methods, including non-learning, machine learning, deep learning, LLM-based, and time series pre-trained approaches. Third, TAB provides a unified and extensible evaluation pipeline for time series anomaly detection, simplifying the process of evaluating TSAD methods and enabling fair comparisons through a consistent experimental setup. Finally, we use TAB to evaluate the performance of 40 multivariate TSAD methods and 46 univariate TSAD methods on all the datasets, employing a wide range of evaluation strategies and metrics. Additionally, we have also launched an online TSAD leaderboard that covers LLM-based and time series pre-trained methods.

---

## 8. q023 (comparative, class_imbalance)

**Question:** What are the drawbacks of manually rebalancing a dataset compared to adjusting how misclassification errors are penalized?

**Generated answer:**

Manually rebalancing a dataset by oversampling minority samples and/or undersampling majority samples can lead to the loss of potentially useful data. Additionally, it can introduce an unnecessary computational burden with the redundant samples created. Adjusting how misclassification errors are penalized (e.g., through cost-sensitive learning) avoids these issues by directly addressing the assumption of equal misclassification costs in real-world applications, where costs can vary significantly between different classes. This approach allows the model to prioritize which errors are more costly, leading to a more adaptive and accurate classifier. [1804.10801, "(untitled section)][11]

**Evidence given to the model:**

**Evidence 1** -- paper_id: `1804.10801`, paper_title: "A Cost-Sensitive Deep Belief Network for Imbalanced Classification", section_title: "(untitled section)"

> approaches, namely data level approaches and algorithm level approaches [11]. The typical data level approaches are based on resampling approaches [12], [13], [14], [15], [16], [17]. Some well-known resampling based approaches include synthetic minority over-sampling technique (SMOTE) [12] and adaptive synthetic sampling approach (ADASYN) [13], etc. SMOTE [12] is an oversampling technique that generates synthetic samples of minority class. ADASYN [13] uses a weighted distribution for different minority class according to their level of difficulty in learning and more synthetic data for minority class. A typical algorithm level approach is called cost-sensitive learning [18], [19], [20], [21], [22]. We focus the study of algorithm level approach in this paper.

Resampling approaches attempt to manually rebalance dataset by oversampling minority samples and/or undersampling majority samples. Unfortunately, such approaches may, on one hand miss out potentially useful data, on the other hand add the computational burden with the redundant samples. Essentially, resampling-based approaches would alter the original distribution of classes. In practice, the assumption that all misclassification errors have equal costs is not true in real-world applications. There could be large differences in terms of costs between different misclassification errors. For instance, in fault diagnosis of tool condition, if we are detecting the healthy state versus failure state of a machine, we know that missing the detection of a failure state may cause a catastrophic accident which costs much higher than the others.

Many conventional approaches presume equal costs for all the classification errors and this assumption usually does not hold in practice. Some real-world problems have drastically various costs for different classes, for example, between failure state and healthy state of a machine. Costsensitive learnings are popular methods that deal with imbalanced classification problems with unknown and unidentical costs on algorithmic level. The intuition of cost-sensitive learning is to assign misclassification costs for each class appropriately. We have seen studies in cost-sensitive neural networks [18], cost-sensitive decision trees [23], cost-sensitive extreme learning machine [20], etc. However, there are few studies on cost-sensitive deep belief networks. Deep belief network (DBN) [24

**Evidence 2** -- paper_id: `1505.01658`, paper_title: "A Survey of Predictive Modelling under Imbalanced Distributions", section_title: "Weighting the Data Space"

> The strategy of weighting the data space is a way of implementing costsensitive learning. In fact, misclassification costs are applied to the given data set with the goal of selecting the best training distribution. Essentially, this method is based on the fact that changing the original sampling distribution by multiplying each case by a factor that is proportional to its importance (relative cost), allows any standard learner to accomplish expected cost minimisation on the original distribution. Although it is a simple technique and easy to apply, it also has some drawbacks. There is a risk of model overfitting and it is also possible that the real cost values are unavailable which can introduce the extra difficulty of exploring effective cost setups.

This approach has a strong theoretical foundation, building on the Translation Theorem derived by Zadrozny et al. (2003). Namely, to obtain a modified distribution biased towards the costly classes, the training set distribution is modified with regards to misclassification costs. Zadrozny et al. (2003) presented two different ways of accomplishing this conversion: in a transparent box or in a black box way. In the first, the weights are provided to the classifier while for the second a careful subsampling is performed according to the same weights. The first approach cannot be applied to an arbitrary learner, while the second one results in severe overfitting if re-sampling with replacement is used. Thus, to overcome the drawbacks of the later approach, the authors have presented a method called costproportionate rejection sampling which accepts each example in the input sample with probability proportional to its associated weight. Wang and Japkowicz (2010) proposes an ensemble of SVMs with asymmetric misclassification costs. The proposed system works by modifying the base classifier (SVM) using costs and uses boosting as the combination scheme.

Table 4: Special-purpose Learning Methods, corresponding section and main bibliographic references

**Evidence 3** -- paper_id: `1505.01658`, paper_title: "A Survey of Predictive Modelling under Imbalanced Distributions", section_title: "Re-sampling"

> Applying re-sampling strategies to obtain a more balanced data distribution is an effective solution to the imbalance problem (Estabrooks et al., 2004;Batuwita and Palade, 2010a;Fernández et al., 2008Fernández et al., , 2010)).

However, changing the data distribution may not be as easy as expected. Decide what is the optimal distribution is not straightforward as it is a domain dependent decision. Moreover, it was proved for classification tasks that a perfectly balanced distribution does not always provide optimal results (Weiss and Provost, 2003). In this context, some solutions were proposed to find the right amount of re-sampling for a data set (Weiss and Provost, 2003;Chawla et al., 2005Chawla et al., , 2008)).

For classification problems, changing the class distribution of the training data improves classifiers performance on an imbalanced context because it imposes non-uniform misclassification costs. This equivalence between the two concepts of altering the data distribution and the misclassification cost ratio is well-known and was first pointed out by Breiman et al. (1984).

The existing re-sampling strategies are based on a diverse set of techniques such as: random under/over-sampling, distance methods, data cleaning approaches, clustering algorithms, synthesising new data or evolutionary algorithms. We now briefly describe the most significant re-sampling strategies.

Two of the most simple re-sampling approaches that can be applied are under-and over-sampling. The first one removes data from the original data set reducing the sample size, while the second one adds data increasing the sample size. In random under-sampling, a random set of majority class examples are discarded. This may eliminate useful examples leading to a worse performance. Oppositely, in random over-sampling, a random set of copies of minority class examples is added to the data. This may increase the likelihood of overfitting, specially for higher over-sampling rates (Chawla et al., 2002;Drummond and Holte, 2003). Moreover, it may decrease the classifier performance and increase the computational effort

**Evidence 4** -- paper_id: `1106.1813`, paper_title: "SMOTE: Synthetic Minority Over-sampling Technique", section_title: "Previous Work: Imbalanced datasets"

> . He finds that metacost improves over either, and that under-sampling is preferable to minority over-sampling. Error-based classifiers are made cost-sensitive. The probability of each class for each example is estimated, and the examples are relabeled optimally with respect to the misclassification costs. The relabeling of the examples expands the decision space as it creates new samples from which the classifier may learn (Domingos, 1999).

A feed-forward neural network trained on an imbalanced dataset may not learn to discriminate enough between classes (DeRouin, Brown, Fausett, & Schneider, 1991). The authors proposed that the learning rate of the neural network be adapted to the statistics of class representation in the data. They calculated an attention factor from the proportion of samples presented to the neural network for training. The learning rate of the network elements was adjusted based on the attention factor. They experimented on an artificially generated training set and on a real-world training set, both with multiple (more than two) classes. They compared this to the approach of replicating the minority class samples to balance the data set used for training. The classification accuracy on the minority class was improved. Lewis and Catlett (1994) examined heterogeneous uncertainty sampling for supervised learning. This method is useful for training samples with uncertain classes. The training samples are labeled incrementally in two phases and the uncertain instances are passed on to the next phase. They modified C4.5 to include a loss ratio for determining the class values at the leaves. The class values were determined by comparison with a probability threshold of LR/(LR + 1), where LR is the loss ratio (Lewis & Catlett, 1994).

The information retrieval (IR) domain (Dumais et al., 1998;Mladenić & Grobelnik, 1999;Lewis & Ringuette, 1994;Cohen, 1995a) also faces the problem of class imbalance in the dataset. A document or web page is converted into a bag-of-words representation; that is, a feature vector reflecting occurrences of words in the page is constructed. Usually, there are very few instances of the interesting category in text

**Evidence 5** -- paper_id: `2010.06479`, paper_title: "Credit card fraud detection using machine learning: A survey", section_title: "Learning to classify unbalanced datasets"

> Typical fraud detection tasks present a strong imbalance in the representations of the classes: Usually there is a majority genuine class that outweighs the mi-nority fraudulent class Ali et al. [2019].

Most learning algorithms are not adapted to a strong imbalance in the representations of classes in the dataset. Therefore, learning from unbalanced dataset is a challenging research question that needs to be considered (Batista et al. [2000]). Weiss and Provost [2001] and Estabrooks et al. [2004] observed that an unbalanced dataset leads to a decrease in the performance of standard learning algorithms such as SVM or random forest. In fact, class imbalance have been shown to produce a negative effect on the performance of a wide variety of classifiers (Chawla [2005]). Japkowicz and Stephen [2002] have shown that skewed class distributions affects negatively the performance of decision trees and neural networks. Visa and Ralescu [2005] drew the same conclusion for neural networks. Kubat and Matwin [1997], Mani and Zhang [2003] and Batista et al. [2004] showed the weakness of k Nearest Neighbors algorithms to imbalanced datasets. Yan et al. [2003] and Wu and Chang [2003] showed that SVM were also weak to skewed class distributions. Overall, most of the classifiers suffer from class imbalance, some more than others.

The strategies used to tackle this issue operate at two different levels: some aim to solve the imbalance of the dataset beforehand whereas others want to adapt the learning algorithm to make it robust to an unbalanced classification task (Chawla et al. [2004], Pozzolo [2015]).

The data level strategies are called like that since they happen during the preprocessing time, before any learning algorithm is applied. They consist in rebalancing the dataset in order to compensate the structural imbalance. The algorithmic level strategies involve methods where the algorithms are designed especially to deal with an unbalanced task and methods where the classification costs of the algorithm are adapted in order to reflect the priorities of the unbalanced classification task. The latter are called cost sensitive classifiers (Elkan [2001]).

The sampling

---

## 9. q027 (comparative, fraud_detection)

**Question:** What shared limitation do earlier graph-based fraud detection models like CARE-GNN and PC-GNN have in common?

**Generated answer:**

Earlier graph-based fraud detection models like CARE-GNN and PC-GNN have the common limitation that they struggle with uncovering the causal nature of each specific case [2402.14708, Related Works]. Additionally, these models are susceptible to being influenced by the surrounding neighbors due to the aggregation mechanism inherent in GNNs [2402.14708, Related Works].

**Evidence given to the model:**

**Evidence 1** -- paper_id: `2402.14708`, paper_title: "CaT-GNN: Enhancing Credit Card Fraud Detection via Causal Temporal Graph Neural Networks", section_title: "Experimental Setup"

> � CARE-GNN The camouflage-resistant GNN-based model tackling fraud detection [Dou et al., 2020]. ❻ PC-GNN. A GNN-based model to address the issue of class imbalance in graph-based fraud detection [Liu et al., 2021]. ❼ GTAN. A semi-supervised GNN-based model that utilizes a gated temporal attention mechanism to analyze credit card transaction data [Xiang et al., 2023]. ❽: CaT-GNN (PL). This variant of the CaT-GNN framework selects environment nodes based on a proportion r e and determines mixup weights a i via a learnable linear layer. ❾: CaT-GNN (PI). This version employs a proportional selection of environment nodes and leverages the nodes' importance scores to inform mixup weights

This variant uses a fixed number of environment nodes. Mixup weights are determined by a learnable linear layer. ❿:CaT-GNN (FI). Combining fixed environmental node selection with importancebased weighting for mixup. Reproducibility In our experiment, the learning rate l r is set to 0.003, and the batch size batch N batch is established at 256. Moreover, the input dropout ratio r dropout is determined to be 0.2, with the number of attention heads N head set to 4, and the hidden dimension d to 256. We employed the Adam optimizer to train the model over N epoch = 100 epochs, incorporating an early stopping mechanism to prevent overfitting. In GraphConsis, CARE-GNN, PC-GNN and GTAN, we used the default parameters suggested by the original paper. In Semi-GNN and Player2Vec, We set the learning rate to 0.01. In YelpChi and Amazon datasets, the train, validation, and test ratio are set to be 40%, 20%, and 40% respectively. In the S-FFSD dataset, we use the first 7 months' transactions as training data, and the rest as test data. Similar to previous work [Liu et al., 2021], we repeat experiments with different random seeds 5 times and

**Evidence 2** -- paper_id: `2503.10058`, paper_title: "Deep Learning Approaches for Anti-Money Laundering on Mobile Transactions: Review, Framework, and Directions", section_title: "D. GNN-based AML"

>  transaction networks by aggregating data across banks and borders, a process constrained by data privacy concerns and banking regulations. Nevertheless, this approach offers valuable insights and a potential direction for cross-border financial crime investigations, particularly in scenarios where international collaboration facilitates the resolution of complex financial crimes.

Similarly, [77] proposes a novel approach that integrates edge orientations and characteristics, such as transaction amounts and frequencies, into a multi-relational GNN model, combined with an adaptive neighbor sampler, to detect illicit transactions in a publicly available Bitcoin dataset [78]. By adopting a multi-relational framework that incorporates both transactional and cooperative relationships as graph representations, the model is designed to identify nodes with similar attributes while effectively distinguishing illicit nodes.

Experimental results reveal that the proposed model, BitcoNN, significantly outperforms existing methods, including GCN, GAT [87], and PC-GNN [88], demonstrating its effectiveness in detecting illicit activities within cryptocurrency networks.

While in [79], the authors investigate group-level interactions in money laundering schemes, where criminals exploit groups of accounts to layer funds and obscure illicit activities. They propose a novel model called Group-aware GNN (GAGNN), which encodes transaction information into graph embeddings and incorporates a scheme for aggregating nodes with similar behaviors to learn patterns of organized activities. The model also utilizes down-sampling and optimization strategies specifically designed for classification tasks. Experiments conducted on a large-scale real-world dataset collected from UnionPay reveal that GAGNN significantly outperforms existing models, including GAT [87], GraphSAGE [89], GCN, Graphormer [90], GraphConsis [91], and PC-GNN [88], in detecting both individual and organized suspicious money laundering transactions. However, in addition to the common limitation of private datasets, the authors acknowledge that the results may be influenced by the current data distribution and patterns, potentially limiting the model's robustness in adapting to dynamically evolving money laundering strategies. To summarize, Table III presents a comparison of GNN-based models along with key insights derived from these proposals. DRL is highly suitable for money laundering detection because it combines the strengths of RL with the powerful representation capabilities of deep learning, making it effective in handling the complexity and dynamism of money laundering

**Evidence 3** -- paper_id: `2402.14708`, paper_title: "CaT-GNN: Enhancing Credit Card Fraud Detection via Causal Temporal Graph Neural Networks", section_title: "Related Works"

>  their models were limited as they only considered individual transactions or cardholders, missing out on the potential of unlabeled data in real-world transactions [Xiang et al., 2023]. GNN-based credit card fraud detection. More recently, the focus has shifted towards graph-based approaches as the use of graph convolutional networks on datasets with partial labels has been effective for predicting node attributes within citation networks so that many GNN-based fraud detectors have been proposed to detect fraud [Wang et al., 2019;Liu et al., 2018]. Concretely, [Dou et al., 2020] introduces CARE-GNN for fraud detection on relational graphs, while [Liu et al., 2021] develops PC-GNN for managing imbalanced learning on graphs. Additionally, [Fiore et al., 2019] presents a generative adversarial network to enhance classification capabilities. [Cheng et al., 2020] suggested a joint feature learning model, concentrating on spatial and temporal patterns. However, these methods often lack the capability to uncover the causal nature of each specific case and are easily influenced by the surrounding neighbors due to the aggregation mechanism inherent in GNNs. Towards this end, we take the first step to propose a structural causal GNN model, which introduces causal intervention and data augmentation mechanism into the aggregation process of GNN.

**Evidence 4** -- paper_id: `2407.06529`, paper_title: "Advanced Financial Fraud Detection Using GNN-CL Model", section_title: "1.Performance comparison"

> Table 2 summarizes the performance comparison between our proposed GNN-CL and other basic algorithms on Yelp dataset, which clearly shows that GNN-CL has an advantage in most evaluation metrics. By integrating reinforcement learning into the feature enhancement process of the center node, the model effectively dealt with the challenge of the feature dilution of the center node when the graph neural network aggregated neighbor information. In contrast, state-of-the-art fraud detection algorithms CARE-GNN and PC-GNN focus on solving the difficult problem of feature disguising and label imbalance.

The experimental results verify that our GNN-CL model outperforms CARE-GNN and PC-GNN in performance. Traditional graph neural network models, such as GCN, process node features according to the original adjacency matrix, which may contain noise and be non-optimized, further highlighting the advantages of GNN-CL innovative method. In order to verify the effectiveness of the proposed central node enhancement module, this study selected the Yelp data set for experiments, and set up the control group: one was the variant model GNN-CL-Y that removed the module, and the other was the model GNN-CL-W that adopted the fixed weight strategy. The experimental results are shown in Figure 2. The experimental results show that GNN-CL-W outperforms GNN-CL-Y in all evaluation indicators, which is specifically reflected in the AUC increased by 0.5 percentage points, the F1 score increased by 0.4%, the Recall increased by 0.3%, and the Precision and Accuracy were also improved. This strongly proves that the introduced central node enhancement module can effectively enhance the fraud detection performance of the model.

The key of graph convolution is to use the information of neighbor nodes for feature aggregation to enhance the classification performance. However, after multiple iterations, it is easy to cause the problem of node feature homogeneity and over-smoothing, that is, the difference between nodes decreases, which affects the discrimination ability. Therefore, the strategy of assigning differentiated weights to central nodes, as shown in this study, is an effective means to mitigate this problem and improve model performance.

**Evidence 5** -- paper_id: `2402.14708`, paper_title: "CaT-GNN: Enhancing Credit Card Fraud Detection via Causal Temporal Graph Neural Networks", section_title: "Performance Comparison (RQ1)"

> In the experiment of credit card fraud detection across three distinct datasets, Cat-GNN showcases superior performance metrics compared to its counterparts. First of all, Cat-GNN achieves the highest AUC in all three datasets, .0207 GraphSAGE 0.5414±0.0029 0.4516±0.0954 0.1806±0.0866 0.7590±0.0053 0.5926±0.0087 0.6597±0.0079 0.6534±0.0095 0.5396±0.0101 0.3881±0.0089 GraphConsis 0.7046±0.0287 0.6023±0.0195 0.3269±0.0186 0.8761±0.0317 0.7725±0.0319 0.7296±0.0301 0.6554±0.0412 0.5436±0.0376 0.3816±0.0341 CARE-GNN 0.7745±0.0281 0.6252±0.0091 0.4238±0.0151 0.8998±0.0925 0.8468±0.0085 0.8117±0.0114 0.6589±0.1078 0.5725±0.0096 0.4004±0.0090 PC-GNN 0.7997±0.0021 0.6429±0.0205 0.4782±0.0194 0.9472±0.0019 0.8798±0.0084 0.8442±0.0096 0.6707±0.0031 0.6051±0.0230 0.4479±0.0210 GTAN 0.8675±0.0036 0.7254±0.0197 0.6425±0.0154 

---