using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static int probeFailures;
    private static object ProbeFailure(string phase, Exception error){
        if (Interlocked.Increment(ref probeFailures)<=5) Console.Error.WriteLine($"{phase}: {error}");
        return new {Error=error.Message,Phase=phase};
    }
    private sealed record ProbeInput(int Part,int Row,int Seed,int Seat,string Primary,string Opponent,
        AutoReplay Replay,int Turn,int Actor,string[] Hand,JsonElement Eot);
    public static int AutoReplyProbe(string[] args)
    {
        var opt=V7Options(args);
        var run=new AutoRun(opt,1);
        var search=AutoSearch(new Dictionary<string,string>{{"rollout_k","1"},{"mull_mode","policy"},{"placement_rule",opt["placement_rule"]}});
        using var model=new AutoStoneGpuClient(V7Required(opt,"model"));
        using var writer=V7Output(V7Required(opt,"out"));
        int n=0,ok=0;
        var watch=System.Diagnostics.Stopwatch.StartNew();
        ThreadPool.GetMinThreads(out int min,out int io);
        ThreadPool.SetMinThreads(Math.Max(run.Workers,min),io);
        Parallel.ForEach(File.ReadLines(opt["input"]).Skip(V7Int(opt,"skip",0)).Take(V7Int(opt,"limit",int.MaxValue)),
            new ParallelOptions{MaxDegreeOfParallelism=run.Workers},line=>{
            var a=JsonSerializer.Deserialize<ProbeInput>(line);
            var rp=a.Replay;
            object result;
            try {
                if(rp.Version!=AutoReplayVersion || rp.Decks!=run.Pool.Sha256 || rp.InferDecks!=run.InferencePool.Sha256 ||
                    rp.PlacementRule!=search.PlacementRule) throw new Exception("settings mismatch");
                var primary=run.Decks.First(d=>d.Label==a.Primary);
                var other=run.Decks.First(d=>d.Label==a.Opponent);
                var (d1,d2)=a.Seat==1?(primary,other):(other,primary);
                int deal=rp.DealSeed??a.Seed;
                var tr=new AutoMatchTrace(deal,d1,d2,run.Brain,true,rp.Privileged){
                    UsesHandTokens=rp.HandTokens,HandLabels=rp.HandLabels,PlacementRule=rp.PlacementRule};
                var game=CreateGame(primary,other,a.Seat,deal,run.Meta);
                int replayed=0; AutoEot eot=null;
                for(int i=0;game.State!=State.COMPLETE && i<rp.Choices.Length;i++){
                    var legal=Legal(game,i);
                    if(AutoLegalHash(legal)!=rp.Legal[i]) throw new Exception($"legal mismatch {i}");
                    var task=legal[rp.Choices[i]];
                    tr.BeforeDecision(game);
                    bool end=task.PlayerTaskType==PlayerTaskType.END_TURN;
                    tr.BeforeEndTurn(game,legal,task);
                    tr.BeforeTask(game,legal,task,end);
                    Apply(game,task);
                    tr.AfterTask(game);
                    if(end && game.Turn==a.Turn && game.CurrentPlayer.PlayerId==3-a.Actor){
                        replayed=i+1; eot=tr.EotSamples.Last();
                        break;
                    }
                }
                if(eot==null || eot.Seat!=a.Actor || eot.Turn!=a.Turn) throw new Exception("missing EOT");
                var expected=JsonSerializer.Deserialize<AutoEot>(a.Eot.GetRawText());
                if(JsonSerializer.Serialize(eot,AutoJson)!=JsonSerializer.Serialize(expected,AutoJson)) throw new Exception("public mismatch");
                if(!Seat(game,3-a.Actor).HandZone.Select(c=>c.Card.Id).SequenceEqual(a.Hand)) throw new Exception("hand mismatch");
                var policy=new AutoStoneSeatPolicy(model,deal,a.Actor,a.Actor==1?d1:d2,0,0,search,tr,0,1);
                // Control: same policy on exact engine states, without fair-view reconstruction.
                if(opt.GetValueOrDefault("native")=="1"){
                    var worlds=new List<object>();
                    for(int w=0;w<4;w++){
                        var g=game.CloneExact(history:true);
                        var fork=tr.ForkReplay(preserveInputs:true);
                        fork.KeepEot=true;

                        int randomSeed=Salt(deal,a.Actor,a.Turn,12071+w);
                        g.SetRandomSeed(randomSeed);
                        g.Player1.DeckZone.Shuffle();
                        g.Player2.DeckZone.Shuffle();
                        int enemy=3-a.Actor;
                        var player=new AutoStoneSeatPolicy(model,randomSeed,enemy,enemy==1?d1:d2,0,0,search,fork,0,1);
                        int start=fork.Log(a.Actor).Count;
                        for(int step=0;step<32 && g.State!=State.COMPLETE;step++){
                            var options=Legal(g,replayed+step);
                            fork.BeforeDecision(g);
                            var move=player.Choose(g,options,false);
                            fork.BeforeEndTurn(g,options,move);
                            fork.BeforeTask(g,options,move,false);
                            Apply(g,move);
                            fork.AfterTask(g);
                            if(move.PlayerTaskType==PlayerTaskType.END_TURN || g.CurrentPlayer.PlayerId==a.Actor)break;
                        }
                        double prob;
                        if(g.State==State.COMPLETE)prob=Winner(g)==0?.5:Winner(g)==a.Actor?1:0;
                        else{
                            var after=fork.EotSamples.Last();
                            if(after.Seat!=enemy)throw new Exception("native missing end");
                            prob=1-ScoreToProb(model.EvaluateValues([after.State],[fork.Log(enemy).Recent()])[0]);
                        }
                        var effects=new double[11];
                        foreach(var e in fork.Log(a.Actor).Since(start)){
                            if(e.IsOwn || e.Turn!=a.Turn || e.Effects==null)continue;
                            effects[0]=e.Effects[11];
                            for(int j=1;j<11;j++)effects[j]+=e.Effects[j];
                        }
                        worlds.Add(new {prob,effects});
                    }
                    result=new {a.Part,a.Row,Values=worlds};
                }else result=new {a.Part,a.Row,Values=policy.ProbeReplies(game,eot.State,opt.GetValueOrDefault("direct")=="1")};
                Interlocked.Increment(ref ok);
            } catch(Exception err) when (err is not OutOfMemoryException) {
                result=new {a.Part,a.Row,Error=err.Message};
                if(Interlocked.Increment(ref probeFailures)<=5) Console.Error.WriteLine(err);
            }
            lock(writer){
                writer.WriteLine(JsonSerializer.Serialize(result));
                if(++n%50==0){writer.Flush();Console.WriteLine($"{n} {ok} {watch.Elapsed.TotalSeconds:F1}s");}
            }
        });
        Console.WriteLine($"done {n} {ok} {watch.Elapsed.TotalSeconds:F1}s");
        return ok>0?0:1;
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        private sealed class ProbeLane(int id,FairBotState state,AutoEventLog log,AutoEventLog original,int hits,int cards)
        {
            public int Id=id, Hits=hits, Cards=cards;
            public FairBotState State=state;
            public AutoEventLog Log=log, Original=original;

        }
        public object[] ProbeReplies(Game game,AutoState encoded,bool direct)
        {
            int turnSeed=Salt(seed,actor,game.Turn), enemy=3-actor;
            var root=FairBotState.Create(game,actor,turnSeed,DeckStyle.Control,
                new FairOptions{TrackOwnDeck=true,Observations=trace.Ledger(actor),RemoveOpponentSecrets=false,
                    MaterializeOwnDeckTriggers=true,ShowOwnCarriedCards=true,ShowPublicCaptures=true});
            var real=RealHand(game,root);
            var viewer=Seat(root.FingerprintGame,enemy);
            var ids=viewer.HandZone.Select(c=>c.Id).ToArray();
            var tokens=encoded.Tokens.Where(t=>t.CardId=="__PUBLIC_OPP_HAND__").ToDictionary(t=>t.Slot,t=>t.Attrs);
            var picks=model.PredictHand(encoded,trace.Log(actor).Recent()).Where(s=>s.Slot<ids.Length)
                .Select(s=>(ids[s.Slot],tokens[s.Slot][3]+tokens[s.Slot][7]+tokens[s.Slot][8]+tokens[s.Slot][9]>0,s.Cards)).ToArray();
            var seen=PublicOriginals(viewer).ToArray();
            var running=new List<ProbeLane>();
            var ended=new List<ProbeLane>();
            var values=new object[direct?4:12];
            int start=trace.Log(actor).Count;
            void Done(ProbeLane l,double prob){
                var effects=new double[11];
                foreach(var e in l.Original.Since(start)){
                    if(e.IsOwn || e.Turn!=game.Turn || e.Effects==null)continue;
                    effects[0]=e.Effects[11];
                    for(int j=1;j<11;j++)effects[j]+=e.Effects[j];
                }
                values[l.Id]=new {prob,effects,l.Hits,l.Cards};
            }
            // Four matched worlds each: deck prior, predicted hand, exact card IDs.
            for(int i=0;i<values.Length;i++){
                int world=i%4;
                var hand=i<4?null:i<8?DrawHand(picks,seen,new Random(Salt(seed,actor,game.Turn,5601+world)),viewer.BaseClass):real;
                try {
                    if(direct){
                        var directView=FairBotState.Create(game,enemy,Salt(seed,actor,game.Turn,12071+world),DeckStyle.Control,
                            new FairOptions{TrackOwnDeck=true,Observations=trace.Ledger(enemy),RemoveOpponentSecrets=false,
                                MaterializeOwnDeckTriggers=true,ShowOwnCarriedCards=true,ShowPublicCaptures=true});
                        if(!Seat(directView.FingerprintGame,enemy).HandZone.Select(c=>c.Card.Id).SequenceEqual(Seat(game,enemy).HandZone.Select(c=>c.Card.Id)))
                            throw new InvalidOperationException("direct hand mismatch");
                        running.Add(new ProbeLane(i,directView,trace.Log(enemy).Clone(),trace.Log(actor).Clone(),ids.Length,ids.Length));
                        continue;
                    }
                    var sampled=root.WithArtificialSeed(world+1);
                    var g=sampled.FingerprintGame;
                    var who=Seat(g,enemy);
                    MaterializeFair(g,who,new Random(Salt(turnSeed,enemy,world)),hand:hand);
                    int right=who.HandZone.Count(c=>real.TryGetValue(c.Id,out var id)&&id==c.Card.Id);
                    if(i>=8 && right!=ids.Length) throw new Exception("true hand not restored");
                    var reply=sampled.ForReply(keepDeckOrder:true);
                    if(reply.CurrentPlayerId!=enemy ||
                       !Seat(reply.FingerprintGame,enemy).HandZone.Select(c=>c.Card.Id).SequenceEqual(who.HandZone.Select(c=>c.Card.Id)))
                        throw new InvalidOperationException("hand changed on reply projection");
                    running.Add(new ProbeLane(i,reply,trace.Log(enemy).Clone(),trace.Log(actor).Clone(),right,ids.Length));
                }catch(Exception ex) when(ex is not OutOfMemoryException){values[i]=ProbeFailure("world",ex);}
            }
            for(int step=0;running.Count>0 && step<32;step++){
                var ask=new List<(ProbeLane l,PlayerTask[] Tasks,PolicyInput Input)>();
                var moves=new List<(ProbeLane l,PlayerTask Task)>();
                foreach(var l in running){
                    try{
                        var tasks=AutoSearchTasks(l.State,search.PlacementRule);
                        if(tasks.Length==0) throw new Exception("no options");
                        if(tasks.Length==1)moves.Add((l,tasks[0]));
                        else ask.Add((l,tasks,SampleSimulationPolicy(l.State,l.Log,tasks,reply:true)));
                    } catch(Exception ex) when(ex is not OutOfMemoryException){values[l.Id]=ProbeFailure("step",ex);}
                }
                if(ask.Count>0){
                    var ans=model.EvaluateSteps(ask.Select(x=>x.Input.State).ToArray(),ask.Select(x=>x.Input.Events).ToArray(),ask.Select(x=>x.Input.Actions).ToArray());
                    for(int k=0;k<ask.Count;k++)moves.Add((ask[k].l,ask[k].Tasks[V7Select(CollapseSlots(ask[k].Input.Actions,ans[k].PolicyLogits),0,random)]));
                }
                running.Clear();
                foreach(var (l,task) in moves){
                    try{
                        var before=l.Log.Before(l.State.FingerprintGame,task);
                        var own=l.Original.Before(l.State.FingerprintGame,task);
                        l.State=l.State.Apply(BotAction.From(task));
                        l.Log.After(l.State.FingerprintGame,before);
                        l.Original.After(l.State.FingerprintGame,own,true);
                        if(l.State.IsTerminal)Done(l,1-ScoreToProb(V7TerminalScore(l.State,1_000_000)));
                        else if(task.PlayerTaskType==PlayerTaskType.END_TURN || l.State.CurrentPlayerId==actor)ended.Add(l);
                        else running.Add(l);
                    }catch(Exception ex) when(ex is not OutOfMemoryException){values[l.Id]=ProbeFailure("step",ex);}
                }
            }
            if(ended.Count>0){
                var scores=model.EvaluateValues(ended.Select(l=>SimulationSample(l.State,l.Log,out _,reply:true,needPointers:false)).ToArray(),ended.Select(l=>l.Log.Recent()).ToArray());
                for(int k=0;k<ended.Count;k++)Done(ended[k],1-ScoreToProb(scores[k]));
            }
            foreach(var lane in running) values[lane.Id]=new {Error="step limit"};
            return values;
        }
    }
}
