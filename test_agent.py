from kaggle_environments import make
from main import agent

def run_test():
    print("Initializing environment...")
    env = make("orbit_wars", debug=True)
    
    print("Running match: Agent vs Random...")
    # Run the agent from main.py against a random agent
    env.run([agent, "random"])
    
    print("Match completed. Saving replay to replay.html...")
    # Save the render to an HTML file
    html_content = env.render(mode="html")
    with open("replay.html", "w", encoding="utf-8") as f:
        f.write(html_content)
    
    # Print the final score
    final_state = env.steps[-1]
    for i, state in enumerate(final_state):
        print(f"Player {i}: reward={state.reward}, status={state.status}")
    
    print("Done! You can open replay.html in your browser.")

if __name__ == "__main__":
    run_test()
