import pandas as pd
import numpy as np

from random import random
from itertools import combinations

# Extracting ELO list, taken from https://www.kaggle.com/datasets/afonsofernandescruz/2026-fifa-world-cup-historical-elo-ratings?resource=download
# (original data source: eloratings.net)
df = pd.read_csv("elo_ratings_wc2026.csv")
df = df[
    df["snapshot_date"] == max(df["snapshot_date"])
                ][["country", "rating"]].set_index("country")    

# Lookup for converting team names to ID values
team_to_id = {team: i for i, team in enumerate(df.index.tolist())}
# ELO scores with team ID as index
elo = df["rating"].to_numpy()
# Matrices of matchup probs and expected goals
win_probabilities = 1 / (1 + 10 ** ((elo[None, :] - elo[:, None]) / 400))
expected_goals = 1.25 * win_probabilities * 2

# INITIALiSE TOURNAMENT STRUCTURE
groups_verbose = {
    "A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"]
    }
group_to_id = {g: i for i, g in enumerate(groups_verbose.keys())}
groups_structure = {}
for group, teams in groups_verbose.items(): # Convert to int representation
    groups_structure[group_to_id[group]] = [team_to_id[team] for team in teams]

round_of_32_verbose = [
    ("E",1), ('1E', 3),
    ("I",1), ('1I', 3),
    ("A", 2), ("B",2),
    ("C", 2), ("F", 1),
    ("K", 2), ("L", 2),
    ("H", 1), ("J", 2),
    ("D", 1), ('1D', 3),
    ("G", 1), ('1G', 3),
    ("C", 1), ("F", 2),
    ("E", 2), ("I", 2),
    ("A", 1), ('1A', 3),
    ("L", 1), ('1L', 3),
    ("J", 1), ("H", 2),
    ("D", 2), ("G", 2),
    ("B", 1), ('1B', 3),
    ("K", 1), ('1K',3)
]
round_of_32_structure = [
    (group_to_id[group] if rank!=3 else group, rank)
    for group, rank in round_of_32_verbose
]

# Creating a lookup for assigning 3rd place match slots
annex_df = pd.read_csv("annex_c.csv")
annex_df['3rdPlaceGroups'] = annex_df['3rdPlaceGroupsString'].apply(
    lambda x: [group_to_id[char] for char in x])
annex_df['3rdPlaceGroups'] = annex_df['3rdPlaceGroups'].apply(
    lambda x: np.sort(x))
annex_lookup = {}
for _, row in annex_df.iterrows():
    key = tuple(sorted(row["3rdPlaceGroups"]))

    annex_lookup[key] = {
        col: row[col]
        for col in annex_df.columns
        if col not in ["3rdPlaceGroups", "3rdPlaceGroupsString"]
    }
for key, value in annex_lookup.items():
    new_value = {}
    for team_a, team_b in value.items():
        new_value[team_a] = group_to_id[team_b[1]]
    annex_lookup[key] = new_value


# GENERATE GROUP RESULTS

def resolve_game(a, b) -> (str, str):
    p_a = win_probabilities[a, b]
    if random() < p_a:
        return a, b
    else:
        return b, a

def resolve_group(teams: [int]):
    n=4 # Count of teams- quicker than assigning len(teams)
    id_to_idx = {team: i for i, team in enumerate(teams)}
    # Initialise output variables
    points = np.zeros(n, dtype=np.int16)
    goals = np.zeros(n, dtype=np.int16)
    gd = np.zeros(n, dtype=np.int16)
    # Generate list of matchups
    pairs = list(combinations(teams, 2))
    a_idx = np.array([id_to_idx[a] for a, b in pairs]) # Reindexed version for vector calculation
    b_idx = np.array([id_to_idx[b] for a, b in pairs])
    a_global = np.array([a for a, b in pairs]) # Uses global indices for lookup tables
    b_global = np.array([b for a, b in pairs])
    # Generate scores & assign results for each game
    a_goals = np.random.poisson(expected_goals[a_global, b_global])
    b_goals = np.random.poisson(expected_goals[b_global, a_global])
    wins_a = a_goals > b_goals
    wins_b = b_goals > a_goals
    draws  = a_goals == b_goals
    # Convert these to points, goals and gd
    points[a_idx[wins_a]] += 3
    points[b_idx[wins_b]] += 3
    points[a_idx[draws]] += 1
    points[b_idx[draws]] += 1
    goals[a_idx] += a_goals
    goals[b_idx] += b_goals
    gd[a_idx] += a_goals - b_goals
    gd[b_idx] += b_goals - a_goals
    
    order = np.lexsort((-goals, -gd, -points))
    rank = np.empty(n, dtype=np.int32)
    rank[order] = np.arange(1, n+1)
    return points, gd, goals, rank


def simulate_tournament(n=4):
    results = {
        "Round of 32": [],
        "Round of 16": [],
        "Quarter final": [],
        "Semi final": [],
        "3rd or better": [],
        "Final": [],
        "Winner": []}
 
    all_teams = []
    all_groups = []
    all_points = []
    all_gd = []
    all_goals = []
    all_rankings = []
    
    for group, teams in groups_structure.items():
        points, gd, goals, rank = resolve_group(teams)
        all_teams.append(np.array(teams))
        all_groups.append(np.full(n, group))
        all_points.append(points)
        all_gd.append(gd)
        all_goals.append(goals)
        all_rankings.append(rank)
        
    teams   = np.concatenate(all_teams)
    groups = np.concatenate(all_groups)
    points  = np.concatenate(all_points)
    gd      = np.concatenate(all_gd)
    goals   = np.concatenate(all_goals)
    rankings    = np.concatenate(all_rankings)
    
    # DETERMINE QUALIFIERS FOR ROUND OF 32
    top2s = np.where((rankings == 1) | (rankings == 2))[0]
    thirds = np.where(rankings == 3)[0]
    order = np.lexsort(
        (-points[thirds],
         -gd[thirds],
         -goals[thirds])
    )
    best8_thirds = thirds[order[:8]]
    qualifiers = teams[np.concatenate([top2s, best8_thirds])]
    thirds_groups = tuple(sorted(groups[best8_thirds]))

    # GENERATE ROUND OF 32 MATCHUPS
    round_of_32 = []
    qual_mask = np.isin(teams, qualifiers)
    draw_mapping = annex_lookup[thirds_groups]
    for group, rank in round_of_32_structure:
        if rank==3:
            group = draw_mapping[group]
        eligible = np.where((rankings == rank
                             ) & (groups == group
                             ) & (qual_mask))[0]
        pick=eligible[0]
        round_of_32.append(teams[pick])
    results["Round of 32"] = round_of_32
        
            
    # COMPUTE SUBSEQUENT ROUNDS
    round_of_16 = []
    for team_a, team_b in zip(round_of_32[::2], round_of_32[1::2]):
        winner, loser = resolve_game(team_a, team_b)
        round_of_16.append(winner)
    results["Round of 16"] = round_of_16
          
    quarter_final = []
    for team_a, team_b in zip(round_of_16[::2], round_of_16[1::2]):
        winner, loser = resolve_game(team_a, team_b)
        quarter_final.append(winner)
    results["Quarter final"] = quarter_final
        
    semi_final = []
    for team_a, team_b in zip(quarter_final[::2], quarter_final[1::2]):
        winner, loser = resolve_game(team_a, team_b)
        semi_final.append(winner)
    results["Semi final"] = semi_final
        
    final = []
    playoff = []
    for team_a, team_b in zip(semi_final[::2], semi_final[1::2]):
        winner, loser = resolve_game(team_a, team_b)
        final.append(winner)
        playoff.append(loser)
    results["Final"] = final
    
    winner, second_place = resolve_game(final[0], final[1])
    third_place, fourth_place = resolve_game(playoff[0], playoff[1])
    
    results.update({
        "3rd or better": [third_place, second_place, winner],
        "Winner": [winner]})
    
    return results


results = []
for i in range(1000000):
    results.append(simulate_tournament())

final_results = {
        "Round of 32": [],
        "Round of 16": [],
        "Quarter final": [],
        "Semi final": [],
        "3rd or better": [],
        "Final": [],
        "Winner": []
        }
for result in results:
    for key, value in result.items():
        final_results[key].extend(int(x) for x in value)

final_final_results = pd.DataFrame(index=df.index)
for team in df.index:
    for key in final_results.keys():
        final_final_results.loc[team,key] = final_results[key].count(team_to_id[team]) / 10000
    
final_final_results.to_csv('FinalResults.csv')