function out = check_npt_matlab2017b(d,nTrials,nCopies,nRestarts,seed,mode)
% Independent numerical consistency checks for Faisal-based NPT examples.
% MATLAB R2017b; base MATLAB only. No Python, Q, SDP, or data files.
% Usage: out=check_npt_matlab2017b(3,10,3,8,2026);
% d=3,4,5,6,7. nTrials=0 skips map/block test, nCopies=0 skips SR2.
% Optional sixth argument 'original' selects the earlier d=3,4 maps.
% Default: improved d=3,4 Werner states; canonical via separable addition.
% Reference: I. Faisal, arXiv:2611.34921v1. Numerical tests are NOT proofs.
if nargin<1, d=3; end
if nargin<2, nTrials=10; end
if nargin<3, nCopies=3; end
if nargin<4, nRestarts=8; end
if nargin<5, seed=2026; end
if nargin<6, mode='improved'; end
assert(strcmp(mode,'improved') || strcmp(mode,'original'));
assert(ismember(d,3:7)); assert(nTrials>=0 && nCopies>=0 && nRestarts>=1);
rng(seed,'twister');
[k,b,c,flags,delta,coeff,addm] = parameters(d,mode);
F=swap_matrix(d); Om=reshape(eye(d),[],1); Delta=spdiags(Om,0,d*d,d*d);
out=struct(); out.d=d; out.seed=seed; out.mode=mode;
fprintf('d=%d, k=%d, sectors=%d, b=%.12g, c=%.12g\n',d,k,flags,b,c);
for variant=1:2
    abc=coeff(variant,:); Rtarget=(abc(1)*speye(d*d)+abc(2)*F+abc(3)*Delta)/abc(4);
    Wpt=(abc(1)*speye(d*d)+abc(2)*(Om*Om')+abc(3)*Delta)/abc(4);
    fprintf('\n%s: trace=%.16g; min rho=%.12g; min PT=%.12g\n', ...
        variant_name(variant),full(trace(Rtarget)),min(eig(full(Rtarget))),min(eig(full(Wpt))));
    assert(abs(trace(Rtarget)-1)<1e-12 && min(eig(full(Rtarget)))>0 && min(eig(full(Wpt)))<0);
    if nTrials>0
        out.block{variant}=block_check(d,k,b,c,flags,(variant-1)*delta,Rtarget,nTrials,(variant-1)*addm);
    end
    if nCopies>0
        p=abc(1)/(-abc(2)); z=abc(3)/(-abc(2));
        out.sr2{variant}=sr2_search(d,p,z,nCopies,nRestarts);
    end
end
if nTrials>0
    fprintf('\nBLOCK POSITIVE CONTROL: deliberately distillable maps (d=3,k=1).\n');
    out.controlBlock=block_check(3,1,-0.9,10,2,0,[],max(5,nTrials));
    if max(out.controlBlock(:,1))<=1+1e-8
        warning('Control not detected; increase nTrials or change seed.');
    end
end
if nCopies>0
    fprintf('\nSR2 POSITIVE CONTROL: d=3,p=1.9; n=1; exact value 1-2/1.9.\n');
    out.controlSR2=sr2_search(3,1.9,0,1,nRestarts);
    assert(abs(out.controlSR2(1)-(1-2/1.9))<1e-8,'SR2 control failed');
end
fprintf('\nPositive SR2 search values are upper bounds on the true minimum, not certificates.\n');
fprintf('Block test covers all z for each sampled y, not all y or tensor powers.\n');
end

function [k,b,c,f,delta,abc,addm]=parameters(d,mode)
addm=0;
% Each row [I coefficient, F coefficient, Delta coefficient, trace].
switch d
 case 3
  k=12; b=-486927/500000; c=1860069/125000; f=2; delta=1e-9;
  abc=[1509525851941 -503176565535 0 12076202970864; ...
      27171465343758253 -9057178179630000 9300345 217371653582835312];
 case 4
  k=7; b=-120527/125000; c=4021553/500000; f=1; delta=1e-8;
  abc=[21326837564414 -5331762902741 0 319902349419660; ...
      17061470093160518 -4265410322192800 44237083 255921880378745420];
 case 5
  k=2; b=-6/7; c=53/20; f=1; delta=1e-5;
  abc=[1849 -371 0 44370;1109402051 -222600000 2597 26622064260];
 case 6
  k=2; b=-3/4; c=13/4; f=1; delta=1e-5;
  abc=[1865 -312 0 65268;46625069 -7800000 104 1631703108];
 case 7
  k=1; b=-31/50; c=48/25; f=2; delta=1e-5;
  abc=[10375 -1488 0 497959;20750025 -2976000 48 995919561];
end
if strcmp(mode,'improved')
 if d==3
  b=-1080/1109; c=11235000/754973; delta=0; addm=62500;
  abc=[187499 -62500 0 1499991;374998 -125000 1 2999985];
 elseif d==4
  b=-889/922; c=118957500/14788603; delta=0; addm=8500;
  abc=[33999 -8500 0 509984;67998 -17000 1 1019972];
 end
end
end

function name=variant_name(v)
if v==1, name='Werner'; else, name='Canonical'; end
end

function a=occupations(d,k)
if d==1, a=k; return; end
a=[];
for s=0:k
    tail=occupations(d-1,k-s);
    a=[a; s*ones(size(tail,1),1),tail]; %#ok<AGROW>
end
end

function [L,M,r]=maps(d,k,b,c,delta)
% Pullbacks of output matrix units. a_i^dag a_j/k in occupation basis.
occ=occupations(d,k); r=size(occ,1); A=cell(d,d);
for i=1:d
 for j=1:d
  col=find(occ(:,j)>0); dest=occ(col,:);
  dest(:,j)=dest(:,j)-1; dest(:,i)=dest(:,i)+1;
  [found,row]=ismember(dest,occ,'rows'); assert(all(found));
  val=sqrt(occ(col,j).*(occ(col,i)+1-(i==j)))/k;
  A{i,j}=sparse(row,col,val,r,r);
 end
end
L=cell(d,d); M=cell(d,d); I=speye(r);
for i=1:d
 for j=1:d
  L{i,j}=c*A{i,j}+(i==j)*I;
  M{i,j}=b*A{j,i}+(i==j)*I+(i==j)*delta*A{i,i};
 end
end
% Ordinary numerical local CP check, no tensor-product certificate used.
assert(min(eig(full(cell2mat(L))))>0 && min(eig(full(cell2mat(M))))>0,'Local CP check failed');
end

function report=block_check(d,k,b,c,flags,delta,target,nTrials,addm)
if nargin<9, addm=0; end
[L,M,r]=maps(d,k,b,c,delta); m=d*d; q=r*r; u=reshape(eye(r),[],1);
G=cell(flags,1); V=cell(flags,1); R=zeros(m);
% Pair labels Alice first, Bob second; MATLAB vector ordering for u is immaterial.
for s=1:flags
 if s==1, A=L; B=M; else, A=M; B=L; end
 gs=cell(m,m); vs=zeros(q,m,m);
 for i=1:m
  ai=floor((i-1)/d)+1; bi=mod(i-1,d)+1;
  for j=1:m
   aj=floor((j-1)/d)+1; bj=mod(j-1,d)+1;
   gs{i,j}=kron(A{ai,aj},B{bi,bj});
   vs(:,i,j)=gs{i,j}*u;
   R(i,j)=R(i,j)+u'*vs(:,i,j);
  end
 end
 G{s}=gs; V{s}=vs;
end
R=(R+R')/2;
% The new canonical examples add a separable Delta term to the Werner
% output. Use d additional one-dimensional matched input sectors, each
% preparing one |ii><ii| with weight lambda. Unmatched sectors have B=0.
diagids=1:(d+1):m; lambda=0;
if addm>0
 lambda=-real(R(2,d+1))/(2*addm); assert(lambda>0);
 R(diagids,diagids)=R(diagids,diagids)+lambda*eye(d);
end
fprintf('Input per sector=%d; tested input vector dimension=%d (all matched sectors).\n',r,flags*q);
if ~isempty(target)
 err=max(max(abs(R/trace(R)-target)));
 fprintf('Map vs claimed state: max entry discrepancy %.3e\n',err);
 assert(err<1e-11,'Map contraction mismatch');
end
[CR,pd]=chol(R,'lower'); assert(pd==0);
report=zeros(nTrials,3);
for t=1:nTrials
 if t==1, y=reshape(eye(d),[],1)/sqrt(d);
 elseif t==2, y=zeros(m,1); y(1)=1;
 else, y=randn(m,1)+1i*randn(m,1); y=y/norm(y); end
 T=zeros(m); res=0;
 for s=1:flags
  H=sparse(q,q); B=zeros(m,q); gs=G{s}; vs=V{s};
  for i=1:m
   for j=1:m
    H=H+(y(i)*conj(y(j)))*gs{i,j};
    B(i,:)=B(i,:)+y(j)*vs(:,i,j).';
   end
  end
  assert(norm(H-H','fro')<1e-10*max(1,norm(H,'fro')));
  H=(H+H')/2;
  % Sparse Cholesky with symmetric fill-reducing ordering; no inverse.
  ord=symamd(H); [CH,pd]=chol(H(ord,ord)); assert(pd==0,'H_y not PD');
  rhs=B'; Z=zeros(q,m); Z(ord,:)=CH\(CH'\rhs(ord,:));
  res=max(res,norm(H*Z-rhs,'fro')/max(1,norm(rhs,'fro')));
  T=T+B*Z;
 end
 % Unmatched flag sectors have B=0, positive H, hence contribute nothing.
 % A one-dimensional product sector contributes lambda to B H^+ B'
 % in its own output direction whenever the corresponding y entry is
 % nonzero (zero otherwise); H^+ denotes the pseudoinverse on support.
 if addm>0
  active=diagids(abs(y(diagids))>0);
  T(active,active)=T(active,active)+lambda*eye(numel(active));
 end
 T=CR\((T+T')/2)/CR'; e=sort(real(eig((T+T')/2)),'descend');
 report(t,:)=[e(1),e(2),res];
 fprintf('y=%3d: mu-1=%+.3e, second=%.9f, residual=%.3e\n',t,e(1)-1,e(2),res);
 if e(1)>1+1e-8, fprintf('  WARNING: numerical violation of reversed block condition.\n'); end
end
end

function F=swap_matrix(d)
[a,b]=ndgrid(0:d-1,0:d-1); i=1+a(:)+d*b(:); j=1+b(:)+d*a(:);
F=sparse(i,j,ones(d*d,1),d*d,d*d);
end

function vals=sr2_search(d,p,z,nCopies,nRestarts)
% W=(pI-Omega+z Delta)/p. Values in the grouped A^n:B^n basis.
om=reshape(eye(d),[],1); W1=speye(d*d)-(sparse(om*om')-z*spdiags(om,0,d*d,d*d))/p;
vals=zeros(nCopies,1); Wpair=1;
for n=1:nCopies
 N=d^n; Wpair=kron(Wpair,W1);
 % Group all Alice and Bob indices. Coefficients C(:) use Alice-fast indexing.
 [a,b]=ndgrid(0:N-1,0:N-1); a=a(:); b=b(:); perm=ones(N*N,1);
 for l=0:n-1
  perm=perm+(mod(floor(a/d^l),d)+d*mod(floor(b/d^l),d))*(d*d)^l;
 end
 W=Wpair(perm,perm); best=inf;
 for s=1:nRestarts
  [U,~]=qr(randn(N,2)+1i*randn(N,2),0); old=inf;
  for it=1:40
   P=kron(speye(N),sparse(U));
   [~,v]=smallest(P'*W*P); C=U*reshape(v,2,N);
   [V,~,~]=svd(C.','econ'); V=V(:,1:2);
   P=kron(sparse(V),speye(N));
   [e,v]=smallest(P'*W*P); C=reshape(v,N,2)*V.';
   [U,~,~]=svd(C,'econ'); U=U(:,1:2);
   if abs(e-old)<1e-11*max(1,abs(e)), break; end
   old=e;
  end
  x=C(:); val=real(x'*W*x/(x'*x)); best=min(best,val);
 end
 vals(n)=best;
 fprintf('SR2 n=%d, best found=%+.12e (%d restarts)\n',n,best,nRestarts);
end
end

function [e,v]=smallest(H)
H=full((H+H')/2); [V,D]=eig(H); [e,i]=min(real(diag(D))); v=V(:,i);
end
