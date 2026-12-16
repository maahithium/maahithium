"""Fixed CPU training experiment: constant, ridge, PyTorch MLP."""
import argparse,json,time
import numpy as np
from data import load_fd001,toy,split,features,training_rows,validation_rows

def metrics(y,p):
    y,p=np.asarray(y),np.asarray(p)
    if y.shape!=p.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(p).all():raise ValueError("Invalid predictions")
    err=p-y
    return {"mae_cycles":float(np.abs(err).mean()),"rmse_cycles":float(np.sqrt(np.mean(err**2))),"bias_cycles":float(err.mean())}

def experiment(train,test,test_labels,epochs=30):
    import torch
    from torch import nn
    torch.manual_seed(42);torch.set_num_threads(1)
    train_ids,val_ids=split(train)
    x,y=training_rows(train,train_ids);v,vy=validation_rows(train,val_ids)
    # All preprocessing statistics fit on training engines only.
    mu=x.mean(axis=0);sd=x.std(axis=0);sd[sd<1e-10]=1
    x=(x-mu)/sd;v=(v-mu)/sd
    def augment(a):return np.column_stack([np.ones(len(a)),a])
    z=augment(x);penalty=np.eye(z.shape[1])*10;penalty[0,0]=0
    beta=np.linalg.solve(z.T@z+penalty,z.T@y)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    xt=torch.tensor(x,dtype=torch.float32);yt=torch.tensor(y/100,dtype=torch.float32)
    rng=np.random.default_rng(44)
    for _ in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(x)),max(1,(len(x)+127)//128)):
            opt.zero_grad();pred=model(xt[ids]).squeeze(-1)
            loss=nn.functional.mse_loss(pred,yt[ids]);loss.backward();opt.step()
    model.eval()
    def mlp(a):
        with torch.no_grad():return model(torch.tensor(a,dtype=torch.float32)).squeeze(-1).numpy()*100
    predictors={"constant":lambda a:np.full(len(a),y.mean()),"ridge":lambda a:augment(a)@beta,"mlp":mlp}
    validation={n:metrics(vy,np.maximum(0,p(v))) for n,p in predictors.items()}
    chosen=min(validation,key=lambda n:validation[n]["mae_cycles"])
    # Official test labels are consulted only after the validation-based choice.
    t=(np.array([features(test[i]) for i in sorted(test)])-mu)/sd
    test_metrics={n:metrics(test_labels,np.maximum(0,p(t))) for n,p in predictors.items()}
    return {"train_engines":len(train_ids),"validation_engines":len(val_ids),"test_engines":len(test),"epochs":epochs,"selected_by_validation_mae":chosen,"validation":validation,"test":test_metrics}
def main():
    p=argparse.ArgumentParser();p.add_argument("--data-dir");p.add_argument("--epochs",type=int,default=30);args=p.parse_args()
    if not 1<=args.epochs<=100: p.error("epochs must be 1–100")
    start=time.perf_counter()
    dataset=load_fd001(args.data_dir) if args.data_dir else toy()
    result=experiment(*dataset,epochs=args.epochs)
    result.update(dataset="NASA C-MAPSS FD001 (local files)" if args.data_dir else "invented synthetic smoke dataset",elapsed_seconds=round(time.perf_counter()-start,3))
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
