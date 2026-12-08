"""Fixed-k GPU greedy steps; host checks EOS once per chunk, counting extra work."""
import torch
import torch.nn.functional as F


class ChunkedGreedy:
    def __init__(self,llm,native_forward,k):
        self.llm=llm;self.forward=native_forward;self.k=k;self.packs={}
        self.pool=torch.cuda.graph_pool_handle();self.allow_build=True;self.calls=[]
    def __call__(self,input_embeds,inputs_mask=None,max_new_tokens=100,temperature=0.,top_k=None,top_p=None,
                 eos_token_id=None,cache_offset=0,input_embed_matrix=None,logit_matrix=None,restrict_tokens=None,
                 attention_mask=None,position_ids=None):
        assert input_embeds.shape[0]==1 and temperature<=0 and position_ids is None and cache_offset==0
        embed=self.llm.embed_tokens.weight if input_embed_matrix is None else input_embed_matrix
        head=self.llm.lm_head.weight if logit_matrix is None else logit_matrix
        tokens=[];total=0;launched=0;initial=input_embeds.shape[1]
        while total<max_new_tokens:
            count=min(self.k,max_new_tokens-total);key=(tuple(input_embeds.shape),count,eos_token_id,restrict_tokens,embed.data_ptr(),head.data_ptr())
            if key not in self.packs:
                assert self.allow_build,('unwarmed chunk',key)
                x=input_embeds.clone()
                def compute():
                    z=x;ys=[];alive=torch.ones((1,),device=x.device,dtype=torch.bool)
                    for _ in range(count):
                        features,_=self.forward(embeddings=z,attention_mask=None,position_ids=None)
                        logits=F.linear(features[:,-1],head)
                        nxt=self.llm.sample_categorical(logits,temperature=0.,restrict_tokens=restrict_tokens)
                        if eos_token_id is not None:
                            nxt=torch.where(alive,nxt,eos_token_id);alive=alive & (nxt!=eos_token_id)
                        ys.append(nxt);z=torch.cat([z,F.embedding(nxt[:,None],embed)],dim=1)
                    return torch.stack(ys,dim=1),z
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    compute();compute()
                stream.synchronize();graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream,pool=self.pool):y,z=compute()
                self.packs[key]=(x,graph,y,z)
            x,graph,y,z=self.packs[key];x.copy_(input_embeds);graph.replay();launched+=count
            values=y[0].tolist();used=count
            if eos_token_id is not None and eos_token_id in values:used=values.index(eos_token_id)+1
            tokens.append(y[:,:used].clone());total+=used
            input_embeds=z[:,:initial+total].clone()
            if used<count or (eos_token_id is not None and values[-1]==eos_token_id):break
        self.calls.append(dict(valid_tokens=total,executed_forwards=launched,extra_forwards=launched-total,
                               host_checks=(launched+self.k-1)//self.k))
        return torch.cat(tokens,dim=1),input_embeds
