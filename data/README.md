# Dataset

The dataset is not included in this repository.

1. Download the [Fake Reviews Dataset](https://www.kaggle.com/datasets/muqaddasejaz/fake-reviews-dataset) from Kaggle.
2. Save the CSV as `data/fake_reviews.csv`.

It has 40,432 rows, split evenly between the two labels:

| Column | Description |
|---|---|
| `category` | Product category (10 in total) |
| `rating` | Star rating, 1 to 5 |
| `label` | `OR` for human-written, `CG` for computer-generated |
| `text_` | Review text |

Source: Salminen, J., Kandpal, C., Kamel, A. M., Jung, S.-G., and Jansen, B. J. (2022). Creating and detecting fake reviews of online products. *Journal of Retailing and Consumer Services*, 64, 102771.
