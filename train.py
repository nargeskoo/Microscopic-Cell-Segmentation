import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
from sklearn.model_selection import train_test_split

SIZE = 128

def load_pairs(root):
    root = Path(root)
    images = sorted((root / 'images').glob('*.png'))
    if len(images) < 10:
        raise ValueError('Provide at least ten paired PNG images and masks.')
    x, y = [], []
    for path in images:
        mask = root / 'masks' / path.name
        if not mask.exists():
            raise FileNotFoundError(mask)
        x.append(np.asarray(Image.open(path).convert('L').resize((SIZE,SIZE), Image.Resampling.BILINEAR), dtype=np.float32)/255)
        y.append((np.asarray(Image.open(mask).convert('L').resize((SIZE,SIZE), Image.Resampling.NEAREST)) > 0).astype(np.float32))
    return np.array(x)[...,None], np.array(y)[...,None]

def dice(y,p):
    y,p = tf.reshape(y,[-1]),tf.reshape(p,[-1])
    return (2*tf.reduce_sum(y*p)+1e-6)/(tf.reduce_sum(y)+tf.reduce_sum(p)+1e-6)

def loss(y,p):
    return tf.reduce_mean(tf.keras.losses.binary_crossentropy(y,p))+1-dice(y,p)

def block(x,n):
    for _ in range(2):
        x=tf.keras.layers.Conv2D(n,3,padding='same',activation='relu')(x)
    return x

def model(unet):
    inp=tf.keras.Input((SIZE,SIZE,1)); a=block(inp,16)
    b=block(tf.keras.layers.MaxPooling2D()(a),32)
    c=block(tf.keras.layers.MaxPooling2D()(b),64)
    for skip,n in [(b,32),(a,16)]:
        c=tf.keras.layers.UpSampling2D()(c)
        if unet: c=tf.keras.layers.Concatenate()([c,skip])
        c=block(c,n)
    return tf.keras.Model(inp,tf.keras.layers.Conv2D(1,1,activation='sigmoid')(c))

def scores(y,p):
    y=y.astype(bool); p=p>=0.5
    tp=np.count_nonzero(y&p); fp=np.count_nonzero(~y&p); fn=np.count_nonzero(y&~p)
    return dict(dice=2*tp/max(1,2*tp+fp+fn),iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn))

def run(root,epochs=15):
    import json
    import matplotlib.pyplot as plt
    tf.keras.utils.set_random_seed(42)
    x,y=load_pairs(root)
    tr,te=train_test_split(np.arange(len(x)),test_size=.2,random_state=42)
    tr,va=train_test_split(tr,test_size=.25,random_state=42)
    # Augment training pairs only, preserving alignment.
    xx=np.concatenate([x[tr],x[tr,:,::-1,:],x[tr,::-1,:,:]])
    yy=np.concatenate([y[tr],y[tr,:,::-1,:],y[tr,::-1,:,:]])
    out=Path('results'); out.mkdir(exist_ok=True)
    report={}
    for name in ['baseline','unet']:
        tf.keras.utils.set_random_seed(42)
        net=model(name=='unet'); net.compile(optimizer='adam',loss=loss,metrics=[dice])
        net.fit(xx,yy,validation_data=(x[va],y[va]),epochs=epochs,batch_size=8,callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
        pred=net.predict(x[te],verbose=0)
        report[name]=scores(y[te],pred)
        net.save(out/f'{name}.keras')
        fig,axes=plt.subplots(min(4,len(te)),3,squeeze=False,figsize=(8,3*min(4,len(te))))
        for i,row in enumerate(axes):
            for ax,img,title in zip(row,[x[te[i]],y[te[i]],pred[i]>=.5],['Input','Ground truth','Prediction']):
                ax.imshow(img.squeeze(),cmap='gray',vmin=0,vmax=1); ax.set_title(title); ax.axis('off')
        fig.tight_layout(); fig.savefig(out/f'{name}.png'); plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(report,indent=2)); print(report)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data',required=True); parser.add_argument('--epochs',type=int,default=15); args=parser.parse_args(); run(args.data,args.epochs)
