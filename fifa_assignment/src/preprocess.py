import pandas as pd
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/players_22.csv", low_memory=False)

print("Dataset Shape:", df.shape)

# -----------------------------
# Select Required Features
# -----------------------------
features = [
    "age",
    "height_cm",
    "weight_kg",
    "overall",
    "potential",
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic",
    "preferred_foot",
    "weak_foot",
    "skill_moves",
    "international_reputation",
    "player_positions"
]

df = df[features]

# Remove goalkeepers because they use different attributes
df = df[~df["player_positions"].str.contains("GK", na=False)]

# -----------------------------
# Remove Missing Values
# -----------------------------
df = df.dropna()

print("After removing missing values:", df.shape)

# -----------------------------
# Convert Positions
# -----------------------------
def simplify_position(position):

    if "GK" in position:
        return "Goalkeeper"

    defenders = ["CB", "LB", "RB", "LWB", "RWB"]
    midfielders = ["CM", "CDM", "CAM", "LM", "RM"]
    forwards = ["ST", "CF", "LW", "RW"]

    for pos in defenders:
        if pos in position:
            return "Defender"

    for pos in midfielders:
        if pos in position:
            return "Midfielder"

    for pos in forwards:
        if pos in position:
            return "Forward"

    return "Other"

df["target"] = df["player_positions"].apply(simplify_position)

print("\nTarget Distribution:")
print(df["target"].value_counts())

# Remove Other class if any
df = df[df["target"] != "Other"]

# -----------------------------
# Encode Preferred Foot
# -----------------------------
foot_encoder = LabelEncoder()
df["preferred_foot"] = foot_encoder.fit_transform(df["preferred_foot"])

print(df["player_positions"].value_counts().head(20))

# -----------------------------
# Encode Target
# -----------------------------
target_encoder = LabelEncoder()
df["target"] = target_encoder.fit_transform(df["target"])



# Remove original position column
df.drop("player_positions", axis=1, inplace=True)

print("\nTarget Classes:")
for i, label in enumerate(target_encoder.classes_):
    print(f"{i} -> {label}")


# -----------------------------
# Save Clean Dataset
# -----------------------------
df.to_csv("data/processed_players.csv", index=False)

print("\nProcessed Dataset Saved Successfully!")

print(df.head())