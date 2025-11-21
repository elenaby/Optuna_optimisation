def objective(trial):
    torch.cuda.empty_cache()
    try:
        # Define device
        device_id = 0
        
        # Suggest hyperparameters
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        dropout_rate = trial.suggest_categorical("dropout_rate", [0.1, 0.2, 0.3, 0.5])
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

        # Create model
        model = ACMIL_GA_Regression(
            input_dim=1024, 
            dim_reduction=128, 
            hidden_dim=64, 
            n_token=trial.suggest_int("n_token", 1, 10),
            output_dim=1
        ).to(f"cuda:{device_id}")

        # Data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=custom_collate_fn
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=custom_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        
        # Early stopping setup
        patience = 5
        no_improve_epochs = 0
        best_val_loss = float('inf')
        max_epochs = 50

        # Training loop
        for epoch in range(max_epochs):
            model.train()
            epoch_train_loss = 0
            num_train_batches = 0
            
            for batch_idx, batch in enumerate(train_loader):
                # Extract features and targets
                features_list = batch[0]  # List with one tensor: [n_patches, 1024]
                targets = batch[1].to(f"cuda:{device_id}").float()
                
                # Debug info (first batch only to avoid too much output)
                if batch_idx == 0:
                    print(f"Epoch {epoch}, Batch {batch_idx}:")
                    print(f"  Input shape: {features_list[0].shape}")
                    print(f"  Targets: {targets}")
                
                # Move input to GPU
                inputs = features_list[0].to(f"cuda:{device_id}")  # [n_patches, 1024]
                
                optimizer.zero_grad()
                
                # Forward pass
                _, slide_preds, _ = model(inputs)
                
                if batch_idx == 0:
                    print(f"  Predictions: {slide_preds}")
                
                # Calculate loss
                loss = F.mse_loss(slide_preds, targets)
                
                if batch_idx == 0:
                    print(f"  Loss: {loss.item():.6f}")
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_train_loss += loss.item()
                num_train_batches += 1
            
            # Calculate average training loss for the epoch
            avg_train_loss = epoch_train_loss / num_train_batches if num_train_batches > 0 else 0

            # Validation loop
            model.eval()
            val_loss = 0
            num_val_batches = 0
            
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    features_list = batch[0]
                    targets = batch[1].to(f"cuda:{device_id}").float()
                    
                    inputs = features_list[0].to(f"cuda:{device_id}")
                    _, slide_preds, _ = model(inputs)
                    
                    batch_loss = F.mse_loss(slide_preds, targets).item()
                    val_loss += batch_loss
                    num_val_batches += 1

            avg_val_loss = val_loss / num_val_batches if num_val_batches > 0 else float('inf')
            
            # Report to Optuna
            trial.report(avg_val_loss, epoch)
            
            print(f"Epoch {epoch}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f}")

            # Early stopping logic
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                no_improve_epochs = 0
                print(f"  → New best validation loss: {best_val_loss:.6f}")
            else:
                no_improve_epochs += 1
                print(f"  → No improvement for {no_improve_epochs} epoch(s)")

            # Check for early stopping
            if no_improve_epochs >= patience:
                print(f"Early stopping at epoch {epoch}, no improvement for {patience} epochs")
                break
                
            # Check for pruning
            if trial.should_prune():
                print(f"Trial pruned at epoch {epoch}")
                raise optuna.TrialPruned()

        print(f"Trial completed with best validation loss: {best_val_loss:.6f}")
        return best_val_loss

    except Exception as e:
        print(f"Trial failed: {str(e)}")
        raise

if __name__ == "__main__":


    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=1)