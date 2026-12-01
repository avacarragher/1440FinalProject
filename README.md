# INFSCI 1440 Final Project - a Twitter analysis of the Israel-Palestine conflict
Nolan Le, Ava Carragher, Karina Feindt, Aisling Beresford

## Data and open-source models
[The dataset origin repository](https://github.com/michelle-odnert/TwitterSentimentAnalysis-Insrael-Palestine/blob/main/README.md)

[The VADER repository](https://github.com/cjhutto/vadersentiment)

[The spaCY website](https://spacy.io/)



## Assumptions, notes, and issues
- NULL's and missing values for likes/retweets/reviews/looks are filled with 0. This may pull many posts down in engagement level
- The engagement level is calculated using columns `Tweet_Number_of_Likes_num`, `Tweet_Number_of_Retweets_num`, `Tweet_Number_of_Reviews_num`, `Tweet_Number_of_Looks_num`. Each column is log-transformed log(1+count) and converted to a z-score (z-score=(x-mean)/sd). Each score is then averaged with equal weight, then min-max scaled. 
- Some of the tweets may contain images/videos that are not visible within `Tweet_Column` when reading this data. This may increase/decrease engagement level
- The images that go along with posts (`Tweet_Image_URL`) are not investigated. This may be worth looking into in a future project
- spaCY uses the most in-depth model available with no run-time constraints
- Polarity or stance is defined hereafter as: -1=Pro-Israel, 0=Neutral, 1=Pro-Palestine. This stance was determined by the original dataset owners manual classification of each tweet. 
- A Kruskal-Wallis statistical test tests whether at least one group differs significantly from the other given 3 or more groups. We are assuming alpha=.05, so if p<0.05, then that means one group differs significantly from the other groups

# Methods and explanations for each graph image
0. **Engagement level distribution** - Distribution of the engagement level across all posts. See above for engagement level calculation method

1. **Top 10 hashtags across all tweets** - Using the collection `Counter` and pandas `dataframe`, gets the most common hashtags. The following hashtags are among the Top 10 in actual content, but are not in the `Keyword` column, just something intersting to note: gaza, hamas, gazagenocide, freepalestine, israelsagenocidalstate
 
2. **SHAPE DISTRIBUTION IS DELETED** - The shape calculations have been deleted in the most recent version

3. **Part-of-speech tag distribution** - Using `spaCY`, keep track of all part-of-speech tags with a simple `Counter` from collection. Displays the distribution as a percentage of all tokens. The part-of-speech tags are as follows: proper noun, noun, punctuation, verb, adjective, adposition (pre/postposition), pronoun, determiner (a, an, the), auxiliary verb (is, has, will), numeral, other, adverb, particle, coordinating conjuction, subordinating conjuction, symbol, interjection. See spaCY documentation for more

4. **Entity distribution and top named entities** - Using `spaCY`, keep track of all entities found and display the top 20. Also keeps track of the numnber of entities by type. The entitiy types are as follows: Geopolotical entitites such as countries/cities/states, nationalities/religious groups/political groups, organizations including companies/agencies/institutions, people, dates, numerals, named events, non-GPE locations, facilities, works of art (books/songs/movies/etc.), times, monetary values, ordinal numbers (first second), products, percentage values, named documents made into laws, and language. See spaCY documentation for more

5. **Engagement level vs. stance** - Using the engagement level calculations above, plots those for the Pro-Israel,Neutral, Pro-Palestine polarity groups of tweets as defined by the dataset owner, and also compares their means and medians. The farthest right graph plots how far away a groups average is from the mean. From the first graph Kruskal-Willis test, at least one group differs significantly from the others. From the overall spearman rho of .107, engagement and the given polarity is not correlated

6. **VADER score distribution** - Using `VaDer`, calculates the sentiment of all tweets, and plots the proportion of negative, neutral, and positive scores, as well as the overall distribution of those scores

7. **VADER score vs. stance** - Using the `VaDer` scores in the previous method, displays the breakdown of sentiments by stance, and those distributions compared with eachother. form the Kruskal-Wallis test, at least one group differs significantly fromt the other

8. **VADER score vs engagement level** - Using the above engagement level calculations and the `VaDer` scores, plots the engagement level for each VaDer score sentiment level. Kurskal-Wallis indicates that none of the groups statistically differ. Then, graphs the VaDer score compared to engagement level. Spearman-rho=0.049 and p=0.0692 does indicate any signicant correlation between the vader score and engagement level. Lastly, bins VaDer scores and gets the average of those bins. 

9. **Most frequent hashtags by stance** - Finds the most frequent hashtags for each stance. Non-solid bars means those hastags can also be found in the `Keyword` column. 

10. **Top 10 terms for dataset topics** -  Using NMF (non-negative matrix factorizations), gets the top 10 words for 5 different topics that are computed across all tweets. 

11. **Dataset topic distribution by stance** -  Plots the percentage of each topic that is present in each stance groups' tweets


