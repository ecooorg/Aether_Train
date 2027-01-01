from aether_core.agent import TrainAgent
from aether_core.population import PolicyPopulation

def test_population_is_bounded_and_deterministic():
    a=PolicyPopulation(seed=4,size=8); b=PolicyPopulation(seed=4,size=8)
    assert a.members==b.members
    best=a.evolve(lambda g: -(g.alpha-.3)**2)
    assert best in a.members
    assert all(.02<=g.alpha<=.8 and .1<=g.gamma<=.99 and .01<=g.epsilon<=.5 for g in a.members)

def test_train_records_transition_in_memory():
    a=TrainAgent(seed=1); result=a.learn("s","a",1,done=True,family="test")
    assert a.episodic.verify() and a.status()["episodes"]==1
    assert a.skills.retrieve({"state":"s"}) and result["episode_id"]
